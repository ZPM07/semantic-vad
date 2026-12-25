"""Позднее слияние: P = sigmoid(a·logit(P_audio) + b·logit(P_text) + c)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.linear_model import LogisticRegression

CLIP = 1e-4


def logit(p: ArrayLike) -> np.ndarray:
    """Логит с обрезкой вероятности до [CLIP, 1-CLIP]."""
    p = np.clip(np.asarray(p, dtype=float), CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def fit_fusion(p_audio: ArrayLike, p_text: ArrayLike, y: ArrayLike) -> dict:
    """Подбор a, b, c без регуляризации (на val)."""
    x = np.stack([logit(p_audio), logit(p_text)], axis=1)
    model = LogisticRegression(C=np.inf, max_iter=5000).fit(x, np.asarray(y, dtype=int))
    a, b = model.coef_[0]
    return {"a": float(a), "b": float(b), "c": float(model.intercept_[0])}


def apply_fusion(weights: dict, p_audio: ArrayLike, p_text: ArrayLike) -> np.ndarray:
    z = weights["a"] * logit(p_audio) + weights["b"] * logit(p_text) + weights["c"]
    return 1 / (1 + np.exp(-z))
