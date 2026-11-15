"""Тесты базлайна тишины: порядок AUC, точки порогов, отсутствие следующей реплики."""

import numpy as np
import pytest

from semantic_vad.baselines import (
    PRODUCTION_SILENCE_S,
    accuracy_at,
    best_threshold,
    silence_scores,
)


def row(gap, label="complete"):
    return {"gap_after": gap, "label": label}


class TestSilenceScores:
    def test_gap_used_directly(self):
        scores = silence_scores([row(0.2), row(1.5)])
        assert scores == pytest.approx([0.2, 1.5])

    def test_last_turn_scores_above_any_gap(self):
        scores = silence_scores([row(None), row(10.0)])
        assert scores[0] > scores[1]


class TestThresholds:
    def test_accuracy_at_production_threshold(self):
        score = np.array([0.1, 0.29, 0.3, 5.0])
        y = np.array([0, 0, 1, 1])
        assert accuracy_at(score, y, PRODUCTION_SILENCE_S) == 1.0

    def test_best_threshold_finds_separation(self):
        score = np.array([0.05, 0.2, 0.9, 2.0])
        y = np.array([0, 0, 1, 1])
        thr, acc = best_threshold(score, y)
        assert acc == 1.0
        assert 0.2 <= thr <= 0.9

    def test_all_one_class_threshold_gives_full_accuracy(self):
        score = np.array([0.1, 5.0])
        y = np.ones(2, dtype=int)
        _, acc = best_threshold(score, y)
        assert acc == 1.0
