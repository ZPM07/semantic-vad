"""Базлайны конца реплики без модели: решение по длительности тишины после реплики.

Акустический VAD телефонии решает «говорящий закончил» по порогу тишины; этот
базлайн воспроизводит его решение на разметке проекта: score = gap_after
(секунды тишины до следующей реплики). Порог 0,3 с — домашний порог продакшена,
лучший порог по accuracy подбирается на train.
"""

import math

import numpy as np

# Порог тишины, при котором акустический VAD продакшена считает реплику оконченной.
PRODUCTION_SILENCE_S = 0.3
# После последней реплики диалога тишина не измерялась — речь не возобновлялась.
NO_NEXT_GAP = math.inf


def silence_scores(rows: list[dict]) -> np.ndarray:
    """Оценка «закончено» по тишине: чем дольше пауза после реплики, тем сильнее «complete»."""
    return np.array(
        [
            row["gap_after"] if row["gap_after"] is not None else NO_NEXT_GAP
            for row in rows
        ],
        dtype=float,
    )


def accuracy_at(score: np.ndarray, y: np.ndarray, threshold: float) -> float:
    """Accuracy правила «complete, если тишина >= threshold» (y: 1=complete, 0=остальное)."""
    pred = score >= threshold
    return float((pred == (y == 1)).mean())


def best_threshold(score: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Порог с максимальным accuracy и сам accuracy; перебираются уникальные значения тишины."""
    candidates = np.unique(score[np.isfinite(score)])
    thresholds = np.concatenate(([candidates.min() - 1.0], candidates))
    accs = [accuracy_at(score, y, float(t)) for t in thresholds]
    i = int(np.argmax(accs))
    return float(thresholds[i]), float(accs[i])
