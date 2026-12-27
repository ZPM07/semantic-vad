"""Два этапа обучения GigaAM и перенос готовых моделей на Smart Turn rus."""

import argparse
import json
import math
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from eval_smart_turn_rus import predict_complete
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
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

from semantic_vad.data import SAMPLE_RATE, decode_wav, load_rus_split
from semantic_vad.dusha import four_label_to_index
from semantic_vad.gigaam_classifier import (
    EotClassifier,
    ctc_vocab,
    load_backbone,
    setup_lora,
)
from semantic_vad.metrics import multiclass_metrics
from semantic_vad.paths import (
    DOMAIN_DEMO_DIR,
    DUSHA_DIR,
    EVAL_RESULTS_DIR,
    SMART_TURN_TEST_RUS_DIR,
)

RUNS = {
    "base": ("mean_max", 0.3),
    "ce_only": ("mean_max", 0.0),
    "mean": ("mean", 0.3),
    "max": ("max", 0.3),
    "attention": ("attention", 0.3),
}
WINDOWS = (1, 2, 4, 8)
SEEDS = (42, 1, 2)
CV_EPOCHS = 5


def split_rows(rows, sizes):
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    if (len(train), len(val)) != sizes or len(rows) != sum(sizes):
        raise ValueError(
            f"ожидалось train/val {sizes}, получено {len(train), len(val)}"
        )
    if {r["call_id"] for r in train} & {r["call_id"] for r in val}:
        raise ValueError("один звонок попал в train и val")
    for key in ("seg_id", "wav"):
        if len({r[key] for r in train + val}) != sum(sizes):
            raise ValueError(f"повтор {key} в манифесте")
    return train, val


def load_corpus(path, sizes):
    with path.open(encoding="utf-8") as f:
        train, val = split_rows([json.loads(s) for s in f if s.strip()], sizes)
    vocab, _ = ctc_vocab()

    def read(rows):
        return list(DushaDataset(rows, path.parent, vocab, four_label_to_index))

    return (
        read(train),
        read(val),
        [r["call_id"] for r in train],
        [r["call_id"] for r in val],
    )


class TrainBatches:
    """Все реплики раз в эпоху. Порядок независим от RNG модели и варианта лосса."""

    def __init__(self, examples, args):
        self.examples, self.batch = examples, args.batch
        self.rng = np.random.default_rng(args.seed)

    def __len__(self):
        return math.ceil(len(self.examples) / self.batch)

    def __iter__(self):
        # Перемешиваем внутри секундных интервалов длины, чтобы сократить паддинг.
        order = self.rng.permutation(len(self.examples))
        order = sorted(order, key=lambda i: len(self.examples[i][0]) // SAMPLE_RATE)
        for start in self.rng.permutation(range(0, len(order), self.batch)):
            yield collate([self.examples[i] for i in order[start : start + self.batch]])


@torch.inference_mode()
def predict(clf, waves, args):
    clf.eval()
    probs = []
    for start in range(0, len(waves), args.batch):
        chunk = waves[start : start + args.batch]
        lengths = torch.tensor([len(w) for w in chunk], device=args.device)
        wav = pad_sequence(chunk, batch_first=True).to(args.device)
        with autocast_context(args.device):
            logits = clf(wav, lengths)
        probs.append(logits.float().softmax(-1).cpu())
    return torch.cat(probs).numpy()


def predict_windows(waves, full, predict_fn, windows=WINDOWS):
    """Режем волну до энкодера. У коротких реплик прогноз сохраняем побитово."""
    for seconds in windows:
        limit = seconds * SAMPLE_RATE
        indices = [i for i, w in enumerate(waves) if len(w) > limit]
        probs = full.copy()
        if indices:
            probs[indices] = predict_fn([waves[i][-limit:] for i in indices])
        yield f"last_{seconds}s", probs


def predict_domain(clf, waves, args):
    full = predict(clf, waves, args)
    predictions = {args.variant: full}
    if args.variant == "base":
        predictions.update(
            predict_windows(waves, full, lambda chunk: predict(clf, chunk, args))
        )
    return predictions


def fit(clf, train, args):
    set_seed(args.seed)
    return lora_epochs(clf, TrainBatches(train, args), args.device, args)


def select_epoch(clf, train, dev, args, folder, stage):
    waves, labels, _ = zip(*dev)
    y = np.array(labels)
    metric = "macro_f1" if stage == "pretrain" else "auc"
    history, best = [], None
    for epoch, (ce, ctc) in enumerate(fit(clf, train, args), 1):
        p = predict(clf, waves, args)
        row = {
            "epoch": epoch,
            "ce": ce,
            "ctc": ctc,
            "macro_f1": multiclass_metrics(p, y, 4)["macro_f1"],
            "auc": float(roc_auc_score(y == 0, p[:, 0])),
        }
        history.append(row)
        if best is None or row[metric] > best[metric]:
            best = row
            if stage == "pretrain":
                torch.save(
                    eot_state(clf, "4class", row["macro_f1"]), folder / "pretrain.pt"
                )
        print(stage, row, flush=True)
        if epoch - best["epoch"] >= args.patience:
            break
    (folder / f"{stage}.json").write_text(
        json.dumps({"best": best, "history": history}, allow_nan=False)
    )
    return best["epoch"]


def train_model(clf, args, folder, pre, domain):
    pre_train, pre_val, _, _ = pre
    train, val, groups, calls = domain
    select_epoch(clf, pre_train, pre_val, args, folder, "pretrain")
    state = torch.load(folder / "pretrain.pt", map_location="cpu", weights_only=True)
    restore_eot_state(clf, state)
    split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    fit_idx, dev_idx = next(split.split(train, groups=groups))
    n = select_epoch(
        clf,
        [train[i] for i in fit_idx],
        [train[i] for i in dev_idx],
        args,
        folder,
        "dev",
    )

    # Сброс адаптеров и оптимизатора. Весь train, тот же график LR до выбранной эпохи.
    restore_eot_state(clf, state)
    history = []
    for epoch, (ce, ctc) in enumerate(islice(fit(clf, train, args), n), 1):
        history.append({"epoch": epoch, "ce": ce, "ctc": ctc})
        print("refit", history[-1], flush=True)
    (folder / "refit.json").write_text(
        json.dumps({"history": history}, allow_nan=False)
    )
    waves, labels, _ = zip(*val)
    predictions = predict_domain(clf, waves, args)
    f1 = multiclass_metrics(predictions[args.variant], labels, 4)["macro_f1"]
    torch.save(eot_state(clf, "4class", f1), folder / "domain.pt")
    np.savez_compressed(
        folder / "predictions.npz",
        y=labels,
        calls=calls,
        lengths=list(map(len, waves)),
        **predictions,
    )


def cross_validate(clf, args, folder, domain):
    """Проверка с одинаковым бюджетом на 16 звонках train, без выбора эпохи."""
    train, _, groups, _ = domain
    state = torch.load(folder / "pretrain.pt", map_location="cpu", weights_only=True)
    folds = np.empty(len(train), dtype=int)
    scores = {}
    for k, (fit_idx, test_idx) in enumerate(GroupKFold(4).split(train, groups=groups)):
        restore_eot_state(clf, state)
        folds[test_idx] = k
        waves = [train[i][0] for i in test_idx]
        epochs = fit(clf, [train[i] for i in fit_idx], args)
        for epoch, losses in enumerate(islice(epochs, CV_EPOCHS)):
            print("fold", k, epoch + 1, losses, flush=True)
            for name, p in predict_domain(clf, waves, args).items():
                if name not in scores:
                    scores[name] = np.full((CV_EPOCHS, len(train)), np.nan, np.float32)
                scores[name][epoch, test_idx] = p[:, 0]
    np.savez_compressed(
        folder / "crossval.npz",
        y=[label == 0 for _, label, _ in train],
        calls=groups,
        folds=folds,
        **scores,
    )


def transfer(clf, args, folder, rows):
    state = torch.load(folder / "domain.pt", map_location="cpu", weights_only=True)
    if state["pooling"] != clf.pooling:
        raise ValueError("пулинг чекпойнта не соответствует варианту")
    restore_eot_state(clf, state)
    waves = [decode_wav(r.audio) for r in rows]

    def infer(chunk):
        return predict_complete(clf, chunk, args.device)

    full = infer(waves)
    windows = WINDOWS if args.variant == "base" else (8,)
    np.savez_compressed(
        folder / "transfer.npz",
        y=[r.label for r in rows],
        lengths=list(map(len, waves)),
        full=full,
        **dict(predict_windows(waves, full, infer, windows)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "crossval", "transfer"])
    parser.add_argument(
        "--out", type=Path, default=EVAL_RESULTS_DIR / "gigaam_ablations"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--variants", choices=RUNS, nargs="+", default=list(RUNS))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    opts = parser.parse_args()
    args = training_parser().parse_args(["--label-scheme", "4class"])
    args.device = torch.device(opts.device)
    if opts.mode == "train":
        pre = load_corpus(DUSHA_DIR / "manifest_10h.jsonl", (18667, 2000))
    if opts.mode != "transfer":
        domain = load_corpus(DOMAIN_DEMO_DIR / "manifest.jsonl", (2266, 630))
    else:
        rows = load_rus_split(SMART_TURN_TEST_RUS_DIR)
        if len(rows) != 1468 or len({r.id for r in rows}) != 1468:
            raise ValueError("нужны 1468 разных id Smart Turn rus test")
    for seed in opts.seeds:
        for name in opts.variants:
            args.seed, args.variant = seed, name
            pooling, args.ctc_weight = RUNS[name]
            folder = opts.out / str(seed) / name
            if opts.mode == "train":
                folder.mkdir(parents=True, exist_ok=False)
            print(seed, name, flush=True)
            backbone = load_backbone()
            set_seed(seed)
            clf = EotClassifier(backbone, n_classes=4, pooling=pooling).to(args.device)
            setup_lora(
                clf, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout
            )
            if opts.mode == "train":
                train_model(clf, args, folder, pre, domain)
            elif opts.mode == "crossval":
                cross_validate(clf, args, folder, domain)
            else:
                transfer(clf, args, folder, rows)


if __name__ == "__main__":
    main()
