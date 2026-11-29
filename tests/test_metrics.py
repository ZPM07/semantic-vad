"""Тесты метрик и бустстрепа (детерминизм, крайние случаи)."""

import numpy as np
import pytest

from semantic_vad import metrics


def test_perfect_prediction():
    y = np.array([0, 1, 0, 1, 1, 0] * 20)
    p = y.astype(float)
    m = metrics.binary_metrics(p, y)
    assert m["accuracy"] == 1.0
    assert m["f1_complete"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0


def test_constant_prediction_below_threshold():
    y = np.array([0, 1, 0, 1] * 10)
    p = np.full_like(y, 0.4, dtype=float)
    m = metrics.binary_metrics(p, y)
    assert m["accuracy"] == 0.5
    assert m["f1_complete"] == 0.0
    assert m["precision_complete"] == 0.0
    assert m["roc_auc"] == pytest.approx(0.5)


def test_best_f1_threshold_separates():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    thr, f1 = metrics.best_f1_threshold(p, y)
    assert f1 == 1.0
    assert 0.2 <= thr <= 0.8


def test_strata_metrics():
    # midfiller-стратегия: 4 incompleter, из них 1 ложный complete -> FPR 0.25
    # endfiller (все incomplete): 4 строки, 3 ложных complete -> FPR 0.75
    p = np.array([0.9, 0.1, 0.2, 0.1, 0.9, 0.6, 0.8, 0.2])
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0])
    mid = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    end = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=bool)
    s = metrics.strata_metrics(p, y, mid, end, thr=0.5)
    assert s["midfiller_false_complete_rate"] == pytest.approx(0.25)
    assert s["endfiller_false_complete_rate"] == pytest.approx(0.75)
    assert s["n_midfiller_incomplete"] == 4
    assert s["n_endfiller"] == 4


def test_bootstrap_deterministic_and_perfect():
    y = np.array([0, 1] * 50)

    def f1(yy, pp):
        return metrics.binary_metrics(pp, yy)["f1_complete"]

    lo1, hi1 = metrics.bootstrap_ci(y, y.astype(float), f1, n_boot=100, seed=42)
    lo2, hi2 = metrics.bootstrap_ci(y, y.astype(float), f1, n_boot=100, seed=42)
    assert (lo1, hi1) == (lo2, hi2)
    assert (lo1, hi1) == (1.0, 1.0)


def test_paired_bootstrap_perfect_vs_reversed():
    y = np.array([0, 1] * 50)
    perfect = y.astype(float)
    reversed_ = 1.0 - perfect
    res = metrics.paired_bootstrap(perfect, reversed_, y, n_boot=100, seed=42)
    assert res["delta_f1_complete"]["point"] == pytest.approx(1.0)
    assert res["delta_f1_complete"]["ci_low"] > 0
    assert res["delta_accuracy"]["point"] == pytest.approx(1.0)
