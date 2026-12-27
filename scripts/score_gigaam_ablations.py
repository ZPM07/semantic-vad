"""Среднее по сидам и парный бутстреп разницы ROC AUC по звонкам."""

import argparse
import json
from pathlib import Path

import numpy as np
from ablate_gigaam import RUNS, WINDOWS, collect, write_json

from semantic_vad.paths import EVAL_RESULTS_DIR


def grouped_auc(labels, scores, groups, counts):
    """ROC AUC Манна — Уитни. Вес каждой пары равен произведению весов звонков."""
    pos, neg = labels == 0, labels != 0
    diff = scores[pos, None] - scores[neg][None, :]
    wins = (diff > 0) + 0.5 * (diff == 0)
    # Суммируем пары сначала по звонкам. Для каждого бутстрепа остаётся матрица 7×7.
    membership = np.eye(counts.shape[1])[groups]
    a, b = membership[pos], membership[neg]
    numerator = ((counts @ (a.T @ wins @ b)) * counts).sum(axis=1)
    denominator = (counts @ a.sum(axis=0)) * (counts @ b.sum(axis=0))
    return np.divide(
        numerator,
        denominator,
        where=denominator > 0,
        out=np.full(len(counts), np.nan),
    )


def compare(root, seeds, n_boot=10000):
    """На всех сидах и вариантах ресемплируем одни и те же целые звонки."""
    if len(set(seeds)) != len(seeds) or not seeds or n_boot < 1:
        raise ValueError("нужны разные сиды и положительное число повторов")
    metrics = [collect(root / str(seed)) for seed in seeds]
    samples = {key: [] for key in metrics[0]}
    with np.load(root / str(seeds[0]) / "base" / "predictions.npz") as data:
        y, calls, lengths = (data[key] for key in ("y", "calls", "lengths"))
    unique, groups = np.unique(calls, return_inverse=True)
    k = len(unique)
    counts = np.random.default_rng(42).multinomial(k, np.full(k, 1 / k), n_boot)
    for seed in seeds:
        for variant in RUNS:
            path = root / str(seed) / variant / "predictions.npz"
            with np.load(path) as data:
                for key, ref in (("y", y), ("calls", calls), ("lengths", lengths)):
                    if not np.array_equal(data[key], ref):
                        raise ValueError(f"{path}: расходится {key}")
                keys = [variant]
                if variant == "base":
                    keys += [f"last_{w}s" for w in WINDOWS]
                for key in keys:
                    samples[key].append(grouped_auc(y, data[key][:, 0], groups, counts))
    out = {}
    for key, values in samples.items():
        rows = [m[key] for m in metrics]
        delta = np.mean(np.subtract(values, samples["base"]), axis=0)
        valid = delta[np.isfinite(delta)]
        if not len(valid):
            raise ValueError("ни одного бутстрепа с обоими классами")
        scores = {
            field: float(np.mean([r[field] for r in rows]))
            for field in ("auc", "delta_auc", "macro_f1", "f1_complete")
        }
        scores["auc_by_seed"] = [r["auc"] for r in rows]
        scores["delta_auc_by_seed"] = [r["delta_auc"] for r in rows]
        scores["paired_delta_auc_ci95"] = np.percentile(valid, [2.5, 97.5]).tolist()
        if "cropped" in rows[0]:
            crop = dict(rows[0]["cropped"])
            for field in ("auc_full", "auc_window"):
                if crop[field] is not None:
                    crop[field] = float(np.mean([r["cropped"][field] for r in rows]))
            scores["cropped"] = crop
        out[key] = scores
    return {"seeds": seeds, "n_calls": k, "n": len(y), "n_boot": n_boot, "scores": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=EVAL_RESULTS_DIR / "gigaam_ablations"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    opts = parser.parse_args()
    result = compare(opts.root, opts.seeds)
    write_json(opts.root / "summary.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
