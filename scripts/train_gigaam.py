"""Обучение бинарного EoT-классификатора на GigaAM v3 CTC: линейная проба / LoRA.

Запуск:
    uv run python scripts/train_gigaam.py --mode probe
    uv run python scripts/train_gigaam.py --mode lora
Выход: data/eval_results/gigaam_linear_probe.json | gigaam_lora_r16.json;
       для lora — веса адаптера и головы в weights/gigaam_eot_lora_best/model.pt.
"""

import argparse
import json
import math
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from semantic_vad import data, metrics
from semantic_vad.gigaam_classifier import (
    EotClassifier,
    load_backbone,
    n_trainable,
    setup_lora,
)
from semantic_vad.paths import (
    EVAL_RESULTS_DIR,
    GIGAAM_WEIGHTS_DIR,
    SMART_TURN_TEST_RUS_DIR,
    SMART_TURN_TRAIN_RUS_DIR,
    WEIGHTS_DIR,
)

SEED = 42
OUT_NAMES = {"probe": "gigaam_linear_probe.json", "lora": "gigaam_lora_r16.json"}


class SnippetDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return torch.from_numpy(data.decode_wav(row.audio)), float(row.label)


def collate(items):
    wavs, labels = zip(*items)
    lengths = torch.tensor([w.numel() for w in wavs])
    batch = nn.utils.rnn.pad_sequence(wavs, batch_first=True)
    return batch, lengths, torch.tensor(labels)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def warmup_cosine_lambda(total_steps: int, warmup_frac: float = 0.05):
    """Лямбда LR: линейный прогрев, затем косинусоидальный спад до 5%."""
    warmup = max(int(warmup_frac * total_steps), 1)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    return lr_lambda


def freeze_batchnorm(clf: nn.Module) -> None:
    """BN в eval-режиме: статистики заморожены, инвариантность к паддингу сохраняется."""
    for module in clf.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.eval()


def autocast_context(device: torch.device):
    return torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )


@torch.no_grad()
def eval_probs(clf, rows, device, batch_size=32) -> np.ndarray:
    loader = DataLoader(
        SnippetDataset(rows), batch_size=batch_size, collate_fn=collate, num_workers=4
    )
    clf.eval()
    probs = []
    for wav, lengths, _ in loader:
        wav, lengths = wav.to(device), lengths.to(device)
        with autocast_context(device):
            probs.append(clf(wav, lengths).sigmoid().reshape(-1).float().cpu())
    return torch.cat(probs).numpy()


@torch.no_grad()
def embed_all(clf, rows, device, batch_size=64) -> torch.Tensor:
    clf.eval()
    loader = DataLoader(
        SnippetDataset(rows), batch_size=batch_size, collate_fn=collate, num_workers=4
    )
    embeddings = []
    for wav, lengths, _ in loader:
        wav, lengths = wav.to(device), lengths.to(device)
        with autocast_context(device):
            embeddings.append(clf.encode(wav, lengths).float().cpu())
    return torch.cat(embeddings)


def val_auc_of(clf, val_rows, device) -> float:
    probs = eval_probs(clf, val_rows, device)
    y = np.array([r.label for r in val_rows])
    return metrics.binary_metrics(probs, y)["roc_auc"]


def train_probe(clf, train_rows, val_rows, device, args):
    """Голова поверх закэшированных frozen-эмбеддингов."""
    train_emb = embed_all(clf, train_rows, device)
    val_emb = embed_all(clf, val_rows, device)
    y_train = torch.tensor([r.label for r in train_rows], dtype=torch.float32)
    loader = DataLoader(
        TensorDataset(train_emb, y_train),
        batch_size=args.batch,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    head_params = [p for p in list(clf.norm.parameters()) + list(clf.head.parameters())]
    optimizer = torch.optim.AdamW(
        head_params, lr=args.lr_head, weight_decay=args.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state, bad_epochs = -1.0, None, 0
    clf.train()
    for epoch in range(args.epochs):
        for emb, y in loader:
            emb, y = emb.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(clf.head(clf.norm(emb)).reshape(-1), y)
            loss.backward()
            optimizer.step()
        auc = val_auc_of(clf, val_rows, device)
        print(f"probe epoch {epoch}: val AUC {auc:.4f}")
        if auc > best_auc:
            best_auc, bad_epochs = auc, 0
            best_state = {
                "norm": {k: v.clone() for k, v in clf.norm.state_dict().items()},
                "head": {k: v.clone() for k, v in clf.head.state_dict().items()},
            }
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    clf.norm.load_state_dict(best_state["norm"])
    clf.head.load_state_dict(best_state["head"])
    return best_auc


def train_lora(clf, train_rows, val_rows, device, args):
    setup_lora(clf, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    print("обучаемых параметров:", n_trainable(clf))
    head_params = list(clf.norm.parameters()) + list(clf.head.parameters())
    lora_params = [
        p for n, p in clf.named_parameters() if p.requires_grad and "lora" in n
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr_head},
            {"params": lora_params, "lr": args.lr_lora},
        ],
        weight_decay=args.weight_decay,
    )
    loader = DataLoader(
        SnippetDataset(train_rows),
        batch_size=args.batch,
        shuffle=True,
        collate_fn=collate,
        num_workers=4,
        drop_last=True,
    )
    steps_per_epoch = max(len(loader), 1)
    total_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine_lambda(total_steps)
    )
    loss_fn = nn.BCEWithLogitsLoss()
    out_dir = WEIGHTS_DIR / "gigaam_eot_lora_best"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_auc, bad_epochs, global_step = -1.0, 0, 0
    for epoch in range(args.epochs):
        clf.train()
        freeze_batchnorm(clf)
        for wav, lengths, y in loader:
            wav, lengths, y = wav.to(device), lengths.to(device), y.to(device)
            with autocast_context(device):
                logit = clf(wav, lengths).reshape(-1)
                loss = loss_fn(logit.float(), y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*head_params, *lora_params], args.grad_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1
        auc = val_auc_of(clf, val_rows, device)
        print(f"lora epoch {epoch}: val AUC {auc:.4f} loss {loss.item():.4f}")
        if auc > best_auc:
            best_auc, bad_epochs = auc, 0
            state = {
                "val_auc": auc,
                "head_state": clf.head.state_dict(),
                "norm_state": clf.norm.state_dict(),
                "lora_state": {
                    k: v.detach().cpu()
                    for k, v in clf.state_dict().items()
                    if "lora" in k
                },
            }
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


def summarize(rows, probs, thr):
    y = np.array([r.label for r in rows])
    mid = np.array([r.midfiller for r in rows])
    end = np.array([r.endfiller for r in rows])
    return {
        "global": metrics.binary_metrics(probs, y, thr),
        "strata": metrics.strata_metrics(probs, y, mid, end, thr),
    }


def bootstrap_block(rows, probs):
    y = np.array([r.label for r in rows])
    out = {}
    for name in ("f1_complete", "accuracy", "roc_auc"):
        fn = lambda yy, pp: metrics.binary_metrics(pp, yy)[name]  # noqa: E731
        lo, hi = metrics.bootstrap_ci(y, probs, fn, n_boot=2000, seed=SEED)
        out[name] = {"ci_low": lo, "ci_high": hi}
    return out


def paired_with_baseline(rows, probs, baseline_name="baseline_smart_turn_v3.2.json"):
    path = EVAL_RESULTS_DIR / baseline_name
    if not path.exists():
        return None
    baseline = json.loads(path.read_text())["probs_test"]
    ids = [r.id for r in rows]
    common = [i for i in ids if i in baseline]
    order = np.array([ids.index(i) for i in common])
    base = np.array([baseline[i] for i in common])
    y = np.array([rows[i].label for i in order])
    return {
        "vs": baseline_name,
        "n": len(common),
        "delta": metrics.paired_bootstrap(
            probs[order], base, y, n_boot=2000, seed=SEED
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["probe", "lora"], required=True)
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
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)

    manifest = json.loads((EVAL_RESULTS_DIR / "splits_seed42.json").read_text())
    train_ids, val_ids, leaked = (
        set(manifest["train_ids"]),
        set(manifest["val_ids"]),
        set(manifest["leaked_ids"]),
    )
    train_rows_all = data.load_rus_split(SMART_TURN_TRAIN_RUS_DIR)
    train_rows = [r for r in train_rows_all if r.id in train_ids]
    val_rows = [r for r in train_rows_all if r.id in val_ids]
    test_rows = data.load_rus_split(SMART_TURN_TEST_RUS_DIR)
    print(
        f"train {len(train_rows)}, val {len(val_rows)}, test {len(test_rows)} "
        f"(исключено утечек: {len(leaked)})"
    )

    backbone = load_backbone(device=str(device))
    clf = EotClassifier(backbone, freeze_backbone=True).to(device)
    print(f"обучаемых параметров (старт): {n_trainable(clf)}")

    if args.mode == "probe":
        best_auc = train_probe(clf, train_rows, val_rows, device, args)
    else:
        best_auc = train_lora(clf, train_rows, val_rows, device, args)
    print(f"лучшая val AUC: {best_auc:.4f}")

    probs_val = eval_probs(clf, val_rows, device)
    probs_test = eval_probs(clf, test_rows, device)
    y_val = np.array([r.label for r in val_rows])
    thr_val, f1_val = metrics.best_f1_threshold(probs_val, y_val)
    y_test = np.array([r.label for r in test_rows])
    thr_test, f1_test_oracle = metrics.best_f1_threshold(probs_test, y_test)

    total_params = sum(p.numel() for p in clf.parameters())
    result = {
        "model": f"gigaam-ctc + {'linear probe' if args.mode == 'probe' else f'LoRA r={args.lora_r}'} + mean/max head",
        "mode": args.mode,
        "config": vars(args),
        "n_trainable": n_trainable(clf),
        "trainable_share": n_trainable(clf) / total_params,
        "best_val_auc": best_auc,
        "val": {
            "at_0.5": summarize(val_rows, probs_val, 0.5),
            "best_f1": {"threshold": thr_val, "f1": f1_val},
        },
        "test": {
            "at_0.5": summarize(test_rows, probs_test, 0.5),
            "at_val_best_thr": summarize(test_rows, probs_test, thr_val),
            "bootstrap_95ci": bootstrap_block(test_rows, probs_test),
            "oracle_best_f1": {"threshold": thr_test, "f1": f1_test_oracle},
        },
        "paired_vs_baseline_test": paired_with_baseline(test_rows, probs_test),
        "probs_test": {r.id: float(p) for r, p in zip(test_rows, probs_test)},
        "probs_val": {r.id: float(p) for r, p in zip(val_rows, probs_val)},
    }
    out_path = EVAL_RESULTS_DIR / OUT_NAMES[args.mode]
    out_path.write_text(json.dumps(result, ensure_ascii=False))
    print(
        f"тест @0.5: {json.dumps(result['test']['at_0.5']['global'], ensure_ascii=False)}"
    )
    print(
        f"тест @val-thr({thr_val:.3f}): {json.dumps(result['test']['at_val_best_thr']['global'], ensure_ascii=False)}"
    )
    print(f"страты @0.5: {result['test']['at_0.5']['strata']}")
    if result["paired_vs_baseline_test"]:
        for key, d in result["paired_vs_baseline_test"]["delta"].items():
            sig = "sig" if d["ci_low"] > 0 else ("neg" if d["ci_high"] < 0 else "ns")
            print(
                f"{key}: {d['point']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] {sig}"
            )
    print("сохранено:", out_path)


if __name__ == "__main__":
    main()
