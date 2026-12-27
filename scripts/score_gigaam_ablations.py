"""Пересчитать опубликованные сравнения или собрать их из трёх полных запусков."""

import argparse
import json
from pathlib import Path

import numpy as np
from ablate_gigaam import CV_EPOCHS, RUNS, SEEDS, WINDOWS
from sklearn.metrics import roc_auc_score
from text_hybrid_our_data import call_weights, compare

from semantic_vad.data import SAMPLE_RATE
from semantic_vad.metrics import multiclass_metrics
from semantic_vad.paths import DOCS_DIR, EVAL_RESULTS_DIR

ARCHIVE = DOCS_DIR / "eval_results" / "gigaam_ablations.npz"


def pack(root):
    """По каждому варианту первая ось — сид. Порядок реплик один для всех."""
    data = {"seeds": SEEDS}
    scores = {}

    def add(folder, source, prefix, shape):
        with np.load(folder / f"{source}.npz") as arrays:
            for key, value in arrays.items():
                if key in ("y", "lengths", "calls", "folds"):
                    ref = data.setdefault(f"{source}_{key}", value)
                    if not np.array_equal(ref, value):
                        raise ValueError(f"{folder}: расходится {key}")
                    continue
                if value.shape != shape or not 0 <= value.min() <= value.max() <= 1:
                    raise ValueError(f"{folder}: неверные прогнозы {key}")
                scores.setdefault(prefix + key, []).append(value)

    for seed in SEEDS:
        for name in RUNS:
            folder = root / str(seed) / name
            add(folder, "predictions", "", (630, 4))
            add(folder, "transfer", f"{name}_", (1468,))
            add(folder, "crossval", "cv_", (CV_EPOCHS, 2266))
            for stage in ("pretrain", "dev", "refit"):
                curve = json.loads((folder / f"{stage}.json").read_text())
                data[f"{stage}_{seed}_{name}"] = json.dumps(curve)
    for key in ("predictions_calls", "crossval_calls"):
        data[key] = np.unique(data[key], return_inverse=True)[1]
    if any(len(v) != len(SEEDS) for v in scores.values()):
        raise ValueError("нужны прогнозы каждого сида")
    return {**data, **{k: np.stack(v) for k, v in scores.items()}}


def mean_auc(y, scores):
    return float(np.mean([roc_auc_score(y, p) for p in scores]))


def cv_curve(y, folds, scores):
    """Сравниваем реплики внутри одного фолда, затем усредняем AUC фолдов и сидов."""
    masks = [folds == k for k in np.unique(folds)]
    return [
        float(np.mean([mean_auc(y[i], p[:, i]) for i in masks]))
        for p in scores.swapaxes(0, 1)
    ]


def report(d):
    y = d["predictions_y"] == 0
    calls = d["predictions_calls"]
    weights = call_weights(calls, n_boot=10000)
    loo = [calls != c for c in np.unique(calls)]
    ref = d["base"][:, :, 0]
    test = d["transfer_y"]
    long = d["transfer_lengths"] > 8 * SAMPLE_RATE
    names = [*RUNS, *(f"last_{w}s" for w in WINDOWS)]
    result = {}
    for name in names:
        p = d[name][:, :, 0]
        delta = compare(p, ref, y, weights)["roc_auc"]
        omitted = [mean_auc(y[i], p[:, i]) - mean_auc(y[i], ref[:, i]) for i in loo]
        native = d[f"{name}_last_8s"] if name in RUNS else d[f"base_{name}"]
        row = {
            "auc": mean_auc(y, p),
            "delta_auc": delta,
            "auc_by_seed": [float(roc_auc_score(y, s)) for s in p],
            "delta_excluding_one_call": [min(omitted), max(omitted)],
            "macro_f1": float(
                np.mean(
                    [
                        multiclass_metrics(a, d["predictions_y"], 4)["macro_f1"]
                        for a in d[name]
                    ]
                )
            ),
            "smart_auc": mean_auc(test, native),
            "smart_accuracy": float(((native >= 0.5) == test).mean()),
            "cv_auc": cv_curve(d["crossval_y"], d["crossval_folds"], d["cv_" + name]),
        }
        if name not in RUNS:
            row["smart_over8"] = mean_auc(test[long], native[:, long])
            limit = int(name.removeprefix("last_").removesuffix("s")) * SAMPLE_RATE
            for prefix, labels, full, cut in (
                ("predictions", y, ref, p),
                ("transfer", test, d["base_full"], native),
            ):
                changed = d[f"{prefix}_lengths"] > limit
                if not np.array_equal(full[:, ~changed], cut[:, ~changed]):
                    raise ValueError("изменились прогнозы на коротких репликах")
                row[prefix + "_cropped"] = {
                    "n": int(changed.sum()),
                    "n_complete": int(labels[changed].sum()),
                    "auc_full": mean_auc(labels[changed], full[:, changed]),
                    "auc_cut": mean_auc(labels[changed], cut[:, changed]),
                }
        result[name] = row
    return {
        "smart_full_auc": mean_auc(test, d["base_full"]),
        "smart_full_over8": mean_auc(test[long], d["base_full"][:, long]),
        "scores": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-runs", type=Path, help="каталог запусков вместо архива")
    args = parser.parse_args()
    if args.from_runs:
        values = pack(args.from_runs)
    else:
        with np.load(ARCHIVE) as archive:
            values = dict(archive)
    print(json.dumps(report(values), indent=2, allow_nan=False))
    if args.from_runs:
        np.savez_compressed(EVAL_RESULTS_DIR / ARCHIVE.name, **values)
