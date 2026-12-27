"""Парные абляции GigaAM. DUSHa 10 ч → вся телефония.

uv run python scripts/ablate_gigaam.py
"""

import argparse
import hashlib
import json
import math
from itertools import islice
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.nn.utils.rnn import pad_sequence
from train_dusha import (
    DushaDataset,
    collate,
    eot_state,
    lora_epochs,
    restore_eot_state,
    training_parser,
)
from train_gigaam import autocast_context, set_seed

from semantic_vad.data import SAMPLE_RATE
from semantic_vad.dusha import CLASSES, four_label_to_index
from semantic_vad.gigaam_classifier import (
    EotClassifier,
    ctc_vocab,
    load_backbone,
    n_trainable,
    setup_lora,
)
from semantic_vad.metrics import multiclass_metrics
from semantic_vad.paths import (
    DOMAIN_DEMO_DIR,
    DUSHA_DIR,
    EVAL_RESULTS_DIR,
    GIGAAM_WEIGHTS_DIR,
)

# Только один фактор меняется относительно первой строки.
RUNS = {
    "base": ("mean_max", 0.3),
    "ce_only": ("mean_max", 0.0),
    "mean": ("mean", 0.3),
    "max": ("max", 0.3),
    "attention": ("attention", 0.3),
}
WINDOWS = (1, 2, 4, 8)


def split_rows(rows):
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    if not train or not val:
        raise ValueError("нужны непустые train и val")
    if {r["call_id"] for r in train} & {r["call_id"] for r in val}:
        raise ValueError("один звонок попал в train и val")
    for field in ("seg_id", "wav"):
        if len({r[field] for r in train + val}) != len(train) + len(val):
            raise ValueError(f"повтор {field} в манифесте")
    return train, val


def ctc_coverage(backbone, train):
    """Между одинаковыми соседними символами CTC нужен кадр для blank."""
    lengths = torch.tensor([len(w) for w, _, _ in train])
    features = backbone.preprocessor.out_len(lengths)
    frames = backbone.encoder.pre_encode.calc_output_length(features)
    needed = torch.tensor([len(t) + int((t[1:] == t[:-1]).sum()) for _, _, t in train])
    return {
        "empty": int((needed == 0).sum()),
        "too_long": int((needed > frames).sum()),
        "alignable": int(((needed > 0) & (needed <= frames)).sum()),
    }


class TrainBatches:
    """Все реплики раз в эпоху. Порядок независим от RNG модели и варианта лосса."""

    def __init__(self, examples, batch, seed):
        self.examples, self.batch = examples, batch
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return math.ceil(len(self.examples) / self.batch)

    def __iter__(self):
        # Перемешиваем внутри секундных интервалов длины, чтобы сократить паддинг.
        order = self.rng.permutation(len(self.examples))
        order = sorted(order, key=lambda i: len(self.examples[i][0]) // SAMPLE_RATE)
        for start in self.rng.permutation(range(0, len(order), self.batch)):
            yield collate([self.examples[i] for i in order[start : start + self.batch]])


@torch.inference_mode()
def predict(clf, waves, device, batch):
    clf.eval()
    probs = []
    for start in range(0, len(waves), batch):
        chunk = waves[start : start + batch]
        lengths = torch.tensor([len(w) for w in chunk], device=device)
        wav = pad_sequence(chunk, batch_first=True).to(device)
        with autocast_context(device):
            logits = clf(wav, lengths)
        probs.append(logits.float().softmax(-1).cpu())
    return torch.cat(probs).numpy()


def predict_windows(waves, full, predict_fn, windows=WINDOWS):
    """Режем исходную волну перед энкодером. Короткие реплики сохраняют свой прогноз."""
    for seconds in windows:
        limit = seconds * SAMPLE_RATE
        indices = [i for i, w in enumerate(waves) if len(w) > limit]
        probs = full.copy()
        if indices:
            probs[indices] = predict_fn([waves[i][-limit:] for i in indices])
        yield f"last_{seconds}s", probs


def auc(y, p):
    # Индекс complete в четырёхклассовой голове равен нулю.
    if not (y == 0).any() or not (y != 0).any():
        return None
    return float(roc_auc_score(y == 0, p[:, 0]))


def summarize(predictions, y, calls, lengths):
    """Парные разности на одних репликах. Чувствительность к исключению звонка."""
    base = predictions["base"]
    base_auc = auc(y, base)
    if base_auc is None:
        raise ValueError("для ROC AUC нужны complete и остальные метки")
    result = {}
    groups = {c: calls != c for c in np.unique(calls)}
    windows = {f"last_{s}s": s * SAMPLE_RATE for s in WINDOWS}
    for name, p in predictions.items():
        score = auc(y, p)
        multi = multiclass_metrics(p, y, n_classes=len(CLASSES))
        row = {
            "auc": score,
            "delta_auc": score - base_auc,
            "macro_f1": multi["macro_f1"],
            "f1_complete": multi["per_class_f1"][0],
        }
        row["delta_without_call"] = {}
        for call, keep in groups.items():
            ref = auc(y[keep], base[keep])
            row["delta_without_call"][call] = (
                auc(y[keep], p[keep]) - ref if ref is not None else None
            )
        if name in windows:
            cut = lengths > windows[name]
            row["cropped"] = {
                "n": int(cut.sum()),
                "n_complete": int((y[cut] == 0).sum()),
                "auc_full": auc(y[cut], base[cut]),
                "auc_window": auc(y[cut], p[cut]),
            }
        result[name] = row
    return result


def domain_dev(rows):
    """Фиксированный сплит для выбора эпохи, целые звонки только из train."""
    groups = [r["call_id"] for r in rows]
    split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    return next(split.split(rows, groups=groups))


def load_corpus(path, sizes, vocab):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    train, val = split_rows(rows)
    if (len(train), len(val)) != sizes:
        raise ValueError(
            f"{path.name}: ожидалось train/val {sizes}, получено {len(train), len(val)}"
        )
    missing = [r["wav"] for r in train + val if not (path.parent / r["wav"]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{path.name}: нет {len(missing)} WAV, первый {missing[0]}"
        )
    parts = [
        list(DushaDataset(part, path.parent, vocab, four_label_to_index))
        for part in (train, val)
    ]
    return train, val, *parts


def save_state(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def check_config(path, config):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"{path}: несовместимый запуск, задайте другой --out")
    else:
        write_json(path, config)


def fit(clf, examples, args):
    set_seed(args.seed)
    batches = TrainBatches(examples, args.batch, args.seed)
    for epoch, (ce, ctc) in enumerate(lora_epochs(clf, batches, args.device, args), 1):
        if not math.isfinite(ce + ctc):
            raise ValueError(f"эпоха {epoch}: нечисловой лосс")
        yield {"epoch": epoch, "ce": ce, "ctc": ctc}


def select_epoch(clf, train, dev, args, folder, stage, metric):
    """Одна и та же ранняя остановка для всех вариантов. Сохраняем кривую целиком."""
    waves, labels, _ = zip(*dev)
    y = np.array(labels)
    history = []
    best = None
    for row in fit(clf, train, args):
        probs = predict(clf, waves, args.device, args.batch)
        row["macro_f1"] = multiclass_metrics(probs, y, len(CLASSES))["macro_f1"]
        row["auc"] = auc(y, probs)
        if row[metric] is None:
            raise ValueError("в dev отсутствует один из классов complete / прочие")
        history.append(row)
        if best is None or row[metric] > best[metric]:
            best = row
            if stage == "pretrain":
                save_state(
                    folder / "pretrain.pt", eot_state(clf, "4class", best["macro_f1"])
                )
        write_json(folder / f"{stage}.json", {"best": best, "history": history})
        print(stage, row, flush=True)
        if row["epoch"] - best["epoch"] >= args.patience:
            break
    return best["epoch"]


def run_condition(name, args, corpus, folder, config):
    pre_train, pre_val, train, fit_idx, dev_idx, waves, y, calls, lengths = corpus
    folder.mkdir(parents=True, exist_ok=True)
    pooling, args.ctc_weight = RUNS[name]
    check_config(
        folder / "settings.json",
        {
            **config,
            "seed": args.seed,
            "pooling": pooling,
            "ctc_weight": args.ctc_weight,
        },
    )
    if (folder / "predictions.npz").is_file():
        return
    start = monotonic()
    backbone = load_backbone()
    set_seed(args.seed)
    clf = EotClassifier(backbone, n_classes=len(CLASSES), pooling=pooling).to(
        args.device
    )
    setup_lora(clf, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    counts = {
        k: ctc_coverage(backbone, v)
        for k, v in (("pretrain", pre_train), ("domain", train))
    }
    if not all(c["alignable"] for c in counts.values()):
        raise ValueError("нет пригодных транскриптов для CTC")
    print(f"seed={args.seed} {name} {counts}", flush=True)
    # Отдельный маркер завершения, чтобы не принять прерванную эпоху за готовый этап.
    state_path = folder / "pretrain.pt"
    done = folder / "pretrain.done"
    if not done.exists():
        epoch = select_epoch(
            clf, pre_train, pre_val, args, folder, "pretrain", "macro_f1"
        )
        done.write_text(str(epoch), encoding="utf-8")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    restore_eot_state(clf, state)
    n = select_epoch(
        clf,
        [train[i] for i in fit_idx],
        [train[i] for i in dev_idx],
        args,
        folder,
        "dev",
        "auc",
    )

    # Сброс адаптеров и оптимизатора. Весь train, тот же график LR до выбранной эпохи.
    restore_eot_state(clf, state)
    history = []
    for row in islice(fit(clf, train, args), n):
        history.append(row)
        print("refit", row, flush=True)
    full = predict(clf, waves, args.device, args.batch)
    f1 = multiclass_metrics(full, y, len(CLASSES))["macro_f1"]
    save_state(folder / "domain.pt", eot_state(clf, "4class", f1))
    predictions = {name: full}
    if name == "base":
        predictions.update(
            predict_windows(
                waves, full, lambda chunk: predict(clf, chunk, args.device, args.batch)
            )
        )
    write_json(
        folder / "refit.json",
        {
            "trainable": n_trainable(clf),
            "ctc_targets": counts,
            "history": history,
            "elapsed_seconds": round(monotonic() - start, 2),
        },
    )
    tmp = folder / "predictions.tmp.npz"
    np.savez_compressed(tmp, y=y, calls=calls, lengths=lengths, **predictions)
    tmp.replace(folder / "predictions.npz")


def collect(folder):
    """Сводим только полные наборы из пяти вариантов по совпадающим строкам."""
    predictions = {}
    for name in RUNS:
        with np.load(folder / name / "predictions.npz") as data:
            if name == "base":
                y, calls, lengths = (data[k] for k in ("y", "calls", "lengths"))
            for k, ref in (("y", y), ("calls", calls), ("lengths", lengths)):
                if not np.array_equal(data[k], ref):
                    raise ValueError(f"{name}: расходится {k}")
            for key in data.files:
                if key not in ("y", "calls", "lengths"):
                    predictions[key] = data[key]
    return summarize(predictions, y, calls, lengths)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain-root", type=Path, default=DOMAIN_DEMO_DIR)
    parser.add_argument("--dusha-root", type=Path, default=DUSHA_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    parser.add_argument("--variants", choices=RUNS, nargs="+", default=list(RUNS))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--out", type=Path, default=EVAL_RESULTS_DIR / "gigaam_ablations"
    )
    opts = parser.parse_args()
    if min(opts.batch, opts.epochs, opts.patience) < 1 or len(set(opts.seeds)) != len(
        opts.seeds
    ):
        parser.error("нужны разные сиды, положительные batch, patience и epochs")
    args = training_parser().parse_args([])
    args.batch, args.epochs, args.patience = opts.batch, opts.epochs, opts.patience
    args.device = torch.device(opts.device)
    pre_manifest = opts.dusha_root / "manifest_10h.jsonl"
    manifest = opts.domain_root / "manifest.jsonl"
    vocab, _ = ctc_vocab()
    _, _, pre_train, pre_val = load_corpus(pre_manifest, (18667, 2000), vocab)
    train_rows, val_rows, train, val = load_corpus(manifest, (2266, 630), vocab)
    fit_idx, dev_idx = domain_dev(train_rows)
    waves, labels, _ = zip(*val)
    calls = np.array([r["call_id"] for r in val_rows])
    lengths = np.array([len(w) for w in waves])
    corpus = (
        pre_train,
        pre_val,
        train,
        fit_idx,
        dev_idx,
        waves,
        np.array(labels),
        calls,
        lengths,
    )
    config = {
        "pretrain_sha256": file_hash(pre_manifest),
        "domain_sha256": file_hash(manifest),
        "weights_sha256": file_hash(GIGAAM_WEIGHTS_DIR / "ctc" / "pytorch_model.bin"),
        "torch": torch.__version__,
        "dev_calls": sorted({train_rows[i]["call_id"] for i in dev_idx}),
        "train_sizes": [
            len(pre_train),
            len(pre_val),
            len(train),
            len(dev_idx),
            len(val),
        ],
        "config": {
            k: getattr(args, k)
            for k in (
                "batch",
                "epochs",
                "patience",
                "lr_head",
                "lr_lora",
                "weight_decay",
                "grad_clip",
                "lora_r",
                "lora_alpha",
                "lora_dropout",
            )
        },
    }
    opts.out.mkdir(exist_ok=True, parents=True)
    check_config(opts.out / "config.json", config)
    for seed in opts.seeds:
        args.seed = seed
        folder = opts.out / str(seed)
        for name in opts.variants:
            run_condition(name, args, corpus, folder / name, config)
        if all((folder / k / "predictions.npz").exists() for k in RUNS):
            write_json(folder / "summary.json", collect(folder))


if __name__ == "__main__":
    main()
