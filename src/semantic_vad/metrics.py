"""Метрики бинарной классификации с детерминированным бутстрепом."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

CI_LEVELS = (2.5, 97.5)
PAIRED_KEYS = ("f1_complete", "accuracy", "roc_auc")


def binary_metrics(p: ArrayLike, y: ArrayLike, thr: float = 0.5) -> dict:
    """Глобальные метрики; positive-класс — complete (1)."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    out = {
        "threshold": float(thr),
        "accuracy": float((pred == y).mean()),
        "f1_complete": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "precision_complete": tp / (tp + fp) if tp + fp else 0.0,
        "recall_complete": tp / (tp + fn) if tp + fn else 0.0,
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
    }
    if len(np.unique(y)) > 1:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
    return out


def best_f1_threshold(p: ArrayLike, y: ArrayLike) -> tuple[float, float]:
    """Порог с максимальным F1 (при равенстве — больший порог). Возвращает (thr, f1)."""
    p = np.asarray(p, dtype=float)
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.unique(p):
        f1 = binary_metrics(p, y, thr=float(thr))["f1_complete"]
        if f1 > best_f1 or (f1 == best_f1 and thr > best_thr):
            best_thr, best_f1 = float(thr), f1
    return best_thr, best_f1


def strata_metrics(
    p: ArrayLike,
    y: ArrayLike,
    midfiller: ArrayLike,
    endfiller: ArrayLike,
    thr: float = 0.5,
) -> dict:
    """Guardrail-страты: доля ложных complete среди неполных реплик со филлерами.

    endfiller в бенчмарке бывает только у incomplete (филлер в конце = «ещё не всё»),
    midfiller встречается у обоих классов — для guardrail берётся его incomplete-часть.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    pred = p >= thr
    mid_incomplete = np.asarray(midfiller, dtype=bool) & (y == 0)
    end_rows = np.asarray(endfiller, dtype=bool)
    return {
        "threshold": float(thr),
        "midfiller_false_complete_rate": (
            float(pred[mid_incomplete].mean()) if mid_incomplete.any() else float("nan")
        ),
        "endfiller_false_complete_rate": (
            float(pred[end_rows].mean()) if end_rows.any() else float("nan")
        ),
        "n_midfiller_incomplete": int(mid_incomplete.sum()),
        "n_endfiller": int(end_rows.sum()),
    }


def multiclass_metrics(probs: ArrayLike, y: ArrayLike, n_classes: int = 3) -> dict:
    """Accuracy, macro-F1, F1 по классам и confusion matrix для многоклассовой головы."""
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=int)
    pred = probs.argmax(axis=-1)
    per_class_f1 = {}
    for c in range(n_classes):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        per_class_f1[c] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(np.mean(list(per_class_f1.values()))),
        "per_class_f1": per_class_f1,
        "confusion": confusion_matrix(y, pred, labels=list(range(n_classes))).tolist(),
    }


def bootstrap_ci(
    y: ArrayLike,
    p: ArrayLike,
    metric: Callable[[NDArray, NDArray], float],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """95% ДИ скалярной метрики metric(y, p) ресемплингом по примерам."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        value = metric(y[idx], p[idx])
        if np.isfinite(value):
            values.append(value)
    lo, hi = np.percentile(values, CI_LEVELS)
    return float(lo), float(hi)


def paired_bootstrap(
    p_a: ArrayLike,
    p_b: ArrayLike,
    y: ArrayLike,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Бутстреп разницы метрик двух моделей на одинаковых примерах: A минус B."""
    p_a = np.asarray(p_a, dtype=float)
    p_b = np.asarray(p_b, dtype=float)
    y = np.asarray(y, dtype=int)

    def deltas(yy: NDArray, pa: NDArray, pb: NDArray) -> dict:
        ma = binary_metrics(pa, yy)
        mb = binary_metrics(pb, yy)
        return {f"delta_{k}": ma[k] - mb[k] for k in PAIRED_KEYS}

    point = deltas(y, p_a, p_b)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        samples.append(deltas(y[idx], p_a[idx], p_b[idx]))
    out = {}
    for key in point:
        vals = np.array([s[key] for s in samples], dtype=float)
        vals = vals[np.isfinite(vals)]
        lo, hi = np.percentile(vals, CI_LEVELS)
        out[key] = {
            "point": point[key],
            "ci_low": float(lo),
            "ci_high": float(hi),
            "n_boot_effective": int(len(vals)),
        }
    return out
