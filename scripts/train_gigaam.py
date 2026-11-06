"""Обучение бинарного EoT-классификатора на GigaAM v3 CTC: линейная проба / LoRA.

Запуск:
    uv run python scripts/train_gigaam.py --mode probe
    uv run python scripts/train_gigaam.py --mode lora
    uv run python scripts/train_gigaam.py --mode lora --prosody --tag s42
Выход: data/eval_results/<имя>.json; для lora — best-веса в weights/gigaam_eot_lora_best*.
"""

import argparse
import json
import math
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from semantic_vad import data, metrics, prosody
from semantic_vad.gigaam_classifier import (
    EotClassifier, load_backbone, n_trainable, setup_lora,
)
from semantic_vad.paths import (
    EVAL_RESULTS_DIR,
    SMART_TURN_TEST_RUS_DIR,
    SMART_TURN_TRAIN_RUS_DIR,
    WEIGHTS_DIR,
)

SEED = 42
BASELINE_NAME = "baseline_smart_turn_v3.2.json"
NO_PROSODY_LORA_NAME = "gigaam_lora_r16.json"


class SnippetDataset(Dataset):
    def __init__(self, rows, feats: np.ndarray | None):
        self.rows = rows
        self.feats = feats

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        wav = torch.from_numpy(data.decode_wav(row.audio))
        feats = (torch.from_numpy(self.feats[index]) if self.feats is not None
                 else torch.zeros(0))
        return wav, feats, float(row.label)


def collate(items):
    wavs, feats, labels = zip(*items)
    lengths = torch.tensor([w.numel() for w in wavs])
    batch = nn.utils.rnn.pad_sequence(wavs, batch_first=True)
    feat_batch = (torch.stack(feats) if feats[0].numel() else None)
    return batch, lengths, feat_batch, torch.tensor(labels)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def freeze_batchnorm(clf: nn.Module) -> None:
    """BN в eval-режиме: статистики заморожены, инвариантность к паддингу сохраняется."""
    for module in clf.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.eval()


def autocast_context(device: torch.device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda")


def extra_of(feat_batch, device) -> torch.Tensor | None:
    return None if feat_batch is None else feat_batch.to(device)


@torch.no_grad()
def eval_probs(clf, rows, feats, device, batch_size=32) -> np.ndarray:
    loader = DataLoader(SnippetDataset(rows, feats), batch_size=batch_size,
                        collate_fn=collate, num_workers=4)
    clf.eval()
    probs = []
    for wav, lengths, feat_batch, _ in loader:
        wav, lengths = wav.to(device), lengths.to(device)
        with autocast_context(device):
            out = clf(wav, lengths, extra_of(feat_batch, device))
            probs.append(out.sigmoid().reshape(-1).float().cpu())
    return torch.cat(probs).numpy()


@torch.no_grad()
def embed_all(clf, rows, feats, device, batch_size=64) -> torch.Tensor:
    clf.eval()
    loader = DataLoader(SnippetDataset(rows, feats), batch_size=batch_size,
                        collate_fn=collate, num_workers=4)
    embeddings = []
    for wav, lengths, _, _ in loader:
        wav, lengths = wav.to(device), lengths.to(device)
        with autocast_context(device):
            embeddings.append(clf.encode(wav, lengths).float().cpu())
    return torch.cat(embeddings)


def val_auc_of(clf, val_rows, val_feats, device) -> float:
    probs = eval_probs(clf, val_rows, val_feats, device)
    y = np.array([r.label for r in val_rows])
    return metrics.binary_metrics(probs, y)["roc_auc"]


def train_probe(clf, train_rows, train_feats, val_rows, val_feats, device, args):
    """Голова поверх закэшированных frozen-эмбеддингов."""
    train_emb = embed_all(clf, train_rows, train_feats, device)
    tensors = [train_emb]
    if train_feats is not None:
        tensors.append(torch.from_numpy(train_feats))
    tensors.append(torch.tensor([r.label for r in train_rows], dtype=torch.float32))
    loader = DataLoader(TensorDataset(*tensors), batch_size=args.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    head_params = list(clf.norm.parameters()) + list(clf.head.parameters())
    optimizer = torch.optim.AdamW(head_params, lr=args.lr_head,
                                  weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(args.epochs):
        for batch in loader:
            emb = batch[0].to(device)
            extra = batch[1].to(device) if len(batch) == 3 else None
            y = batch[-1].to(device)
            optimizer.zero_grad()
            loss = loss_fn(clf.head_forward(emb, extra).reshape(-1), y)
            loss.backward()
            optimizer.step()
        auc = val_auc_of(clf, val_rows, val_feats, device)
        print(f"probe epoch {epoch}: val AUC {auc:.4f}")
        if auc > best_auc:
            best_auc, bad_epochs = auc, 0
            best_state = {"norm": {k: v.clone() for k, v in clf.norm.state_dict().items()},
                          "head": {k: v.clone() for k, v in clf.head.state_dict().items()}}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    clf.norm.load_state_dict(best_state["norm"])
    clf.head.load_state_dict(best_state["head"])
    return best_auc


def train_lora(clf, train_rows, train_feats, val_rows, val_feats, device, args,
               out_dir):
    setup_lora(clf, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    print("обучаемых параметров:", n_trainable(clf))
    head_params = list(clf.norm.parameters()) + list(clf.head.parameters())
    lora_params = [p for n, p in clf.named_parameters()
                   if p.requires_grad and "lora" in n]
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": args.lr_head},
         {"params": lora_params, "lr": args.lr_lora}],
        weight_decay=args.weight_decay)
    loader = DataLoader(SnippetDataset(train_rows, train_feats), batch_size=args.batch,
                        shuffle=True, collate_fn=collate, num_workers=4, drop_last=True)
    steps_per_epoch = max(len(loader), 1)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(int(0.05 * total_steps), 1)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_fn = nn.BCEWithLogitsLoss()
    out_dir.mkdir(parents=True, exist_ok=True)
    best_auc, bad_epochs = -1.0, 0
    for epoch in range(args.epochs):
        clf.train()
        freeze_batchnorm(clf)
        for wav, lengths, feat_batch, y in loader:
            wav = wav.to(device)
            lengths = lengths.to(device)
            y = y.to(device)
            with autocast_context(device):
                logit = clf(wav, lengths, extra_of(feat_batch, device)).reshape(-1)
                loss = loss_fn(logit.float(), y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*head_params, *lora_params], args.grad_clip)
            optimizer.step()
            scheduler.step()
        auc = val_auc_of(clf, val_rows, val_feats, device)
        print(f"lora epoch {epoch}: val AUC {auc:.4f} loss {loss.item():.4f}")
        if auc > best_auc:
            best_auc, bad_epochs = auc, 0
            state = {"val_auc": auc, "extra_dim": clf.extra_dim,
                     "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
                     "seed": args.seed,
                     "head_state": clf.head.state_dict(),
                     "norm_state": clf.norm.state_dict(),
                     "lora_state": {k: v.detach().cpu() for k, v in clf.state_dict().items()
                                    if "lora" in k}}
            torch.save(state, out_dir / "model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    best = torch.load(out_dir / "model.pt", weights_only=False)
    clf.head.load_state_dict(best["head_state"])
    clf.norm.load_state_dict(best["norm_state"])
    clf.load_state_dict(best["lora_state"], strict=False)
    return best_auc


def load_prosody(rows_fit: list, *row_groups: list) -> list[np.ndarray]:
    """Кэш utt-level просодии по исходным wav; z-норма по статистикам rows_fit.

    Возвращает нормализованные признаки для каждой группы строк (float32).
    """
    cache_path = EVAL_RESULTS_DIR / "prosody_feats.npz"
    unique: dict[str, data.SnippetRow] = {}
    for row in list(rows_fit) + [r for g in row_groups for r in g]:
        unique.setdefault(row.id, row)
    ids = list(unique)

    if cache_path.exists():
        raw = np.load(cache_path)
        valid = list(raw["ids"]) == ids
        feats, mean, std = (raw["feats"], raw["mean"], raw["std"]) if valid \
            else (None, None, None)
    else:
        feats = None
    if feats is None:
        feats = np.zeros((len(ids), prosody.FEATURE_DIM))
        for i, rid in enumerate(ids):
            feats[i] = prosody.compute_features(
                data.decode_wav(unique[rid].audio))
            if (i + 1) % 2000 == 0:
                print(f"prosody features: {i + 1}/{len(ids)}")
        positions = {rid: i for i, rid in enumerate(ids)}
        fit_idx = np.array([positions[r.id] for r in rows_fit])
        normalizer = prosody.ProsodyNormalizer().fit(feats[fit_idx])
        np.savez_compressed(cache_path, ids=np.array(ids), feats=feats,
                            mean=normalizer.mean, std=normalizer.std)
        mean, std = normalizer.mean, normalizer.std
    normalizer = prosody.ProsodyNormalizer.from_dict({"mean": mean, "std": std})
    z = normalizer.transform(feats)
    by_id = dict(zip(ids, z))
    return [np.stack([by_id[r.id] for r in group]).astype(np.float32)
            for group in row_groups]


def summarize(rows, probs, thr):
    y = np.array([r.label for r in rows])
    mid = np.array([r.midfiller for r in rows])
    end = np.array([r.endfiller for r in rows])
    return {"global": metrics.binary_metrics(probs, y, thr),
            "strata": metrics.strata_metrics(probs, y, mid, end, thr)}


def bootstrap_block(rows, probs):
    y = np.array([r.label for r in rows])
    out = {}
    for name in ("f1_complete", "accuracy", "roc_auc"):
        fn = lambda yy, pp: metrics.binary_metrics(pp, yy)[name]  # noqa: E731
        lo, hi = metrics.bootstrap_ci(y, probs, fn, n_boot=2000, seed=SEED)
        out[name] = {"ci_low": lo, "ci_high": hi}
    return out


def paired_against(rows, probs, artifact_name):
    path = EVAL_RESULTS_DIR / artifact_name
    if not path.exists():
        return None
    ref = json.loads(path.read_text())["probs_test"]
    ids = [r.id for r in rows]
    base = np.array([ref[i] for i in ids])
    y = np.array([r.label for r in rows])
    return {"vs": artifact_name, "n": len(ids),
            "delta": metrics.paired_bootstrap(probs, base, y, n_boot=2000, seed=SEED)}


def print_paired(name, block):
    if not block:
        return
    for key, d in block["delta"].items():
        sig = "sig" if d["ci_low"] > 0 else ("neg" if d["ci_high"] < 0 else "ns")
        print(f"{name} {key}: {d['point']:+.4f} [{d['ci_low']:+.4f}, "
              f"{d['ci_high']:+.4f}] {sig}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["probe", "lora"], required=True)
    parser.add_argument("--prosody", action="store_true",
                        help="конкатенировать utt-level просодические признаки к pooled-вектору")
    parser.add_argument("--tag", default="", help="суффикс имени артефакта (например сид)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-lora", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)

    manifest = json.loads((EVAL_RESULTS_DIR / "splits_seed42.json").read_text())
    train_ids, val_ids = set(manifest["train_ids"]), set(manifest["val_ids"])
    train_rows_all = data.load_rus_split(SMART_TURN_TRAIN_RUS_DIR)
    train_rows = [r for r in train_rows_all if r.id in train_ids]
    val_rows = [r for r in train_rows_all if r.id in val_ids]
    test_rows = data.load_rus_split(SMART_TURN_TEST_RUS_DIR)
    print(f"train {len(train_rows)}, val {len(val_rows)}, test {len(test_rows)}")

    train_feats = val_feats = test_feats = None
    extra_dim = 0
    if args.prosody:
        extra_dim = prosody.FEATURE_DIM
        train_feats, val_feats, test_feats = load_prosody(
            train_rows, train_rows, val_rows, test_rows)

    backbone = load_backbone(device=str(device))
    clf = EotClassifier(backbone, freeze_backbone=True, extra_dim=extra_dim).to(device)
    print(f"обучаемых параметров (старт): {n_trainable(clf)}")

    suffix = ("_prosody" if args.prosody else "") + (f"_{args.tag}" if args.tag else "")
    if args.mode == "probe":
        best_auc = train_probe(clf, train_rows, train_feats, val_rows, val_feats,
                               device, args)
        out_name = f"gigaam_linear_probe{suffix}.json"
    else:
        out_dir = WEIGHTS_DIR / f"gigaam_eot_lora_best{suffix}"
        best_auc = train_lora(clf, train_rows, train_feats, val_rows, val_feats,
                              device, args, out_dir)
        out_name = f"gigaam_lora_r{args.lora_r}{suffix}.json"
    print(f"лучшая val AUC: {best_auc:.4f}")

    probs_val = eval_probs(clf, val_rows, val_feats, device)
    probs_test = eval_probs(clf, test_rows, test_feats, device)
    y_val = np.array([r.label for r in val_rows])
    thr_val, f1_val = metrics.best_f1_threshold(probs_val, y_val)

    result = {
        "model": (f"gigaam-ctc + {'linear probe' if args.mode == 'probe' else f'LoRA r={args.lora_r}'}"
                  f" + mean/max head{'+prosody' if args.prosody else ''}"),
        "mode": args.mode, "prosody": args.prosody, "config": vars(args),
        "n_trainable": n_trainable(clf),
        "trainable_share": n_trainable(clf) / sum(p.numel() for p in clf.parameters()),
        "best_val_auc": best_auc,
        "val": {"at_0.5": summarize(val_rows, probs_val, 0.5),
                "best_f1": {"threshold": thr_val, "f1": f1_val}},
        "test": {"at_0.5": summarize(test_rows, probs_test, 0.5),
                 "at_val_best_thr": summarize(test_rows, probs_test, thr_val),
                 "bootstrap_95ci": bootstrap_block(test_rows, probs_test)},
        "probs_test": {r.id: float(p) for r, p in zip(test_rows, probs_test)},
        "probs_val": {r.id: float(p) for r, p in zip(val_rows, probs_val)},
    }
    paired_names = [BASELINE_NAME]
    if args.prosody:
        paired_names.append(NO_PROSODY_LORA_NAME)
    for name in paired_names:
        key = "paired_vs_" + name.removesuffix(".json")
        result[key] = paired_against(test_rows, probs_test, name)

    out_path = EVAL_RESULTS_DIR / out_name
    out_path.write_text(json.dumps(result, ensure_ascii=False))
    print(f"тест @0.5: {json.dumps(result['test']['at_0.5']['global'], ensure_ascii=False)}")
    print(f"страты @0.5: {result['test']['at_0.5']['strata']}")
    for name in paired_names:
        print_paired(name, result["paired_vs_" + name.removesuffix(".json")])
    print("сохранено:", out_path)


if __name__ == "__main__":
    main()
