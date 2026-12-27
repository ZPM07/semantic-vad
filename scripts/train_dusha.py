"""Обучение EoT-классификатора на DUSHa-манифесте (схема кита).

GigaAM v3 CTC (заморожен) + LoRA (r16, alpha 32, dropout 0.05) + MLP-голова;
лосс: cross-entropy + 0.3 * CTC по целевой транскрипции сегмента. Чекпойнт —
по val macro-F1. Схема меток: --label-scheme 3class (кит:
complete/incomplete/backchannel, wait слит с incomplete) или complete_vs_rest
(бинарная голова complete против остального).

Запуск: uv run python scripts/train_dusha.py [--epochs 15] [--batch 16]
Выход:  data/eval_results/gigaam_dusha_lora.json;
        weights/gigaam_eot_dusha_lora_best/model.pt (LoRA + голова).
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from train_gigaam import (
    autocast_context,
    freeze_batchnorm,
    set_seed,
    warmup_cosine_lambda,
)

from semantic_vad import metrics
from semantic_vad.dusha import (
    LABEL_ARITY,
    LABEL_SCHEME_CLASSES,
    LABEL_SCHEMES,
    target_plain_text,
)
from semantic_vad.gigaam_classifier import (
    EotClassifier,
    ctc_frames_loss,
    ctc_vocab,
    encode_frames,
    load_backbone,
    n_trainable,
    setup_lora,
    text_to_ids,
)
from semantic_vad.paths import DUSHA_DIR, EVAL_RESULTS_DIR, WEIGHTS_DIR

SEED = 42
SCHEME_BY_ARITY = {arity: scheme for scheme, arity in LABEL_ARITY.items()}


def checkpoint_meta(checkpoint: Path) -> tuple[int, str]:
    """Размер головы и схема меток чекпойнта model.pt формата train_dusha.py.

    У чекпойнтов, сохранённых до появления схемы меток, поля label_scheme нет:
    размер головы берётся из формы последнего слоя, схема — по арности.
    """
    init = torch.load(checkpoint, weights_only=False, map_location="cpu")
    if "mlp_state" not in init:
        raise ValueError(
            f"{checkpoint}: ожидался чекпойнт train_dusha.py (ключ mlp_state), "
            f"найдены ключи: {sorted(init)}"
        )
    n_classes = int(init.get("n_classes") or init["mlp_state"]["4.weight"].shape[0])
    return n_classes, init.get("label_scheme") or SCHEME_BY_ARITY[n_classes]


class DushaDataset(Dataset):
    """Строка манифеста → (волна float32, индекс класса, id-символы CTC-мишени)."""

    def __init__(
        self,
        rows: list[dict],
        root: Path,
        vocab: list[str],
        label_of=LABEL_SCHEMES["3class"],
    ):
        self.rows = rows
        self.root = root
        self.vocab = vocab
        self.label_of = label_of

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        wav, sr = sf.read(self.root / row["wav"], dtype="float32")
        if wav.ndim > 1 or sr != 16000:
            raise ValueError(
                f"{row['wav']}: ожидалось моно 16 кГц, получено {wav.ndim}x{sr}"
            )
        target = torch.tensor(
            text_to_ids(target_plain_text(row["target"]), self.vocab), dtype=torch.long
        )
        return torch.from_numpy(wav), self.label_of(row["label"]), target


def collate(items):
    wavs, ys, targets = zip(*items)
    lengths = torch.tensor([w.numel() for w in wavs])
    batch = nn.utils.rnn.pad_sequence(wavs, batch_first=True)
    target_lens = torch.tensor([t.numel() for t in targets], dtype=torch.long)
    padded = pad_sequence(targets, batch_first=True, padding_value=0)
    return batch, lengths, torch.tensor(ys, dtype=torch.long), padded, target_lens


def label_fn(args) -> Callable[[str], int]:
    """Метка манифеста → индекс головы для схемы из args."""
    return LABEL_SCHEMES[args.label_scheme]


def loader_for(rows, root, vocab, args, shuffle: bool) -> DataLoader:
    label_of = label_fn(args)
    sampler = None
    if shuffle and args.balance_classes:
        counts = Counter(label_of(r["label"]) for r in rows)
        weights = [1.0 / counts[label_of(r["label"])] for r in rows]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights))
    return DataLoader(
        DushaDataset(rows, root, vocab, label_of),
        batch_size=args.batch,
        shuffle=sampler is None and shuffle,
        sampler=sampler,
        collate_fn=collate,
        num_workers=4,
        drop_last=shuffle,
    )


def eot_state(clf, label_scheme: str, val_macro_f1: float) -> dict:
    """Малый чекпойнт без замороженных весов GigaAM."""
    state = {
        "val_macro_f1": val_macro_f1,
        "label_scheme": label_scheme,
        "n_classes": clf.n_classes,
        "mlp_state": clf.mlp.state_dict(),
        "lora_state": {
            k: v.detach().cpu() for k, v in clf.state_dict().items() if "lora" in k
        },
        "pooling": clf.pooling,
    }
    if clf.query is not None:
        state["query"] = clf.query.detach().cpu()
    return state


def restore_eot_state(clf, state: dict) -> None:
    """Старые чекпойнты использовали только mean+max."""
    clf.set_pooling(state.get("pooling", "mean_max"))
    if clf.query is not None:
        with torch.no_grad():
            clf.query.copy_(state["query"])
    clf.mlp.load_state_dict(state["mlp_state"])
    result = clf.load_state_dict(state["lora_state"], strict=False)
    bad = [k for k in (*result.missing_keys, *result.unexpected_keys) if "lora" in k]
    if bad:
        raise ValueError(f"LoRA-адаптер не загрузился целиком: {bad[:3]} ...")


def load_eot_checkpoint(
    clf, checkpoint: Path, device: torch.device, lora_r: int = 16, lora_alpha: int = 32
) -> dict:
    """Загружает model.pt (head + LoRA) в.clf.

    LoRA-ключи чекпойнта существуют только после инъекции адаптеров, поэтому
    инъекция выполняется ДО загрузки; соответствие ключей проверяется — молча
    потерянный strict=False адаптер обесценивает любую оценку.
    """
    init = torch.load(checkpoint, weights_only=False, map_location=device)
    setup_lora(clf, r=lora_r, alpha=lora_alpha, dropout=0.0)
    restore_eot_state(clf, init)
    return init


@torch.no_grad()
def eval_probs(clf, rows, root, vocab, device, args) -> np.ndarray:
    clf.eval()
    probs = []
    for wav, lengths, _, _, _ in loader_for(rows, root, vocab, args, shuffle=False):
        wav, lengths = wav.to(device), lengths.to(device)
        with autocast_context(device):
            logits = clf(wav, lengths)
        probs.append(logits.float().softmax(-1).cpu())
    return torch.cat(probs).numpy()


def lora_epochs(clf, loader, device, args):
    """Общий цикл LoRA + CE (+CTC). Выбор эпохи остаётся у вызывающего кода."""
    if not any("lora" in name for name, _ in clf.named_parameters()):
        setup_lora(clf, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    print("обучаемых параметров:", n_trainable(clf))
    head_params = list(clf.mlp.parameters())
    if clf.query is not None:
        head_params.append(clf.query)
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
    total_steps = max(len(loader), 1) * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine_lambda(total_steps)
    )
    for _ in range(args.epochs):
        clf.train()
        freeze_batchnorm(clf)
        ce_sum = ctc_sum = 0.0
        for wav, lengths, y, targets, target_lens in loader:
            wav = wav.to(device)
            lengths, y, targets, target_lens = (
                t.to(device) for t in (lengths, y, targets, target_lens)
            )
            with autocast_context(device):
                enc, enc_len = encode_frames(clf, wav, lengths)
                logits = clf.head_from_frames(enc, enc_len)
                ce = F.cross_entropy(logits.float(), y)
                if args.ctc_weight:
                    # CTC-ветка (вспомогательный лосс кита) градиентом возвращает
                    # энкодеру акустико-фонетическую привязку; log_probs внутри — fp32
                    ctc = ctc_frames_loss(clf, enc, enc_len, targets, target_lens)
                else:
                    ctc = ce.new_zeros(())
            loss = ce + args.ctc_weight * ctc
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*head_params, *lora_params], args.grad_clip)
            optimizer.step()
            scheduler.step()
            ce_sum += ce.item()
            ctc_sum += ctc.item()
        yield ce_sum / max(len(loader), 1), ctc_sum / max(len(loader), 1)


def train_lora_ctc(clf, train_rows, val_rows, root, vocab, device, args):
    loader = loader_for(train_rows, root, vocab, args, shuffle=True)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    label_of = label_fn(args)
    y_val = np.array([label_of(r["label"]) for r in val_rows])

    best_f1, bad_epochs = -1.0, 0
    history: list[dict] = []
    for epoch, (ce, ctc) in enumerate(lora_epochs(clf, loader, device, args)):
        probs = eval_probs(clf, val_rows, root, vocab, device, args)
        m = metrics.multiclass_metrics(probs, y_val, n_classes=args.n_classes)
        row = {
            "epoch": epoch,
            "ce": ce,
            "ctc": ctc,
            "val_macro_f1": m["macro_f1"],
            "val_accuracy": m["accuracy"],
        }
        history.append(row)
        print(
            f"dusha epoch {epoch}: ce {row['ce']:.4f} ctc {row['ctc']:.4f} "
            f"val macro-F1 {m['macro_f1']:.4f} acc {m['accuracy']:.4f}"
        )
        if m["macro_f1"] > best_f1:
            best_f1, bad_epochs = m["macro_f1"], 0
            torch.save(eot_state(clf, args.label_scheme, best_f1), out_dir / "model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    best = torch.load(out_dir / "model.pt", weights_only=False)
    restore_eot_state(clf, best)
    return best_f1, history


def training_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DUSHA_DIR / "manifest.jsonl")
    parser.add_argument("--root", type=Path, default=DUSHA_DIR)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-lora", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument(
        "--label-scheme",
        choices=sorted(LABEL_ARITY),
        default="3class",
        help="3class — контракт кита (3 класса); "
        "complete_vs_rest — бинарная голова complete против остального (2 класса)",
    )
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--out-dir", type=Path, default=WEIGHTS_DIR / "gigaam_eot_dusha_lora_best"
    )
    parser.add_argument(
        "--out-json", type=Path, default=EVAL_RESULTS_DIR / "gigaam_dusha_lora.json"
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="дообучение с чекпойнта (model.pt претрейна), а не со случайной головы",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--balance-classes",
        action="store_true",
        help="уравновесить классы в обучающих батчах (WeightedRandomSampler)",
    )
    return parser


def main() -> None:
    args = training_parser().parse_args()
    # Размер головы задаётся схемой меток — отдельного флага нет, чтобы голову
    # нельзя было рассогласовать с разметкой.
    args.n_classes = LABEL_ARITY[args.label_scheme]

    set_seed(args.seed)
    device = torch.device(args.device)

    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    print(
        f"train {len(train_rows)} {dict(Counter(r['label'] for r in train_rows))}, "
        f"val {len(val_rows)} {dict(Counter(r['label'] for r in val_rows))}"
    )

    vocab, _ = ctc_vocab()
    backbone = load_backbone(device=str(device))
    clf = EotClassifier(backbone, freeze_backbone=True, n_classes=args.n_classes).to(
        device
    )
    if args.init_checkpoint:
        init = load_eot_checkpoint(
            clf, args.init_checkpoint, device, args.lora_r, args.lora_alpha
        )
        print(
            f"старт с чекпойнта {args.init_checkpoint} (val macro-F1 {init['val_macro_f1']:.4f})"
        )
    print(f"обучаемых параметров (до обучения): {n_trainable(clf)}")

    best_f1, history = train_lora_ctc(
        clf, train_rows, val_rows, args.root, vocab, device, args
    )
    print(f"лучшая val macro-F1: {best_f1:.4f}")

    label_of = label_fn(args)
    y_val = np.array([label_of(r["label"]) for r in val_rows])
    probs_val = eval_probs(clf, val_rows, args.root, vocab, device, args)
    val_metrics = metrics.multiclass_metrics(probs_val, y_val, n_classes=args.n_classes)

    result = {
        "model": (
            f"gigaam-ctc + LoRA r16 + MLP head ({args.n_classes} класса) "
            f"+ CTC aux {args.ctc_weight}"
        ),
        "config": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "n_trainable": n_trainable(clf),
        "best_val_macro_f1": best_f1,
        "history": history,
        "val": val_metrics,
        "probs_val": {
            r["seg_id"]: [float(x) for x in p] for r, p in zip(val_rows, probs_val)
        },
    }
    out_path = args.out_json
    out_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(
        f"val финал: acc {val_metrics['accuracy']:.4f} macro-F1 {val_metrics['macro_f1']:.4f}"
    )
    print(
        f"confusion (строки — истина: {', '.join(LABEL_SCHEME_CLASSES[args.label_scheme])}):",
        val_metrics["confusion"],
    )
    print("сохранено:", out_path)


if __name__ == "__main__":
    main()
