import numpy as np

from semantic_vad.fusion import apply_fusion, fit_fusion, logit
from semantic_vad.text_classifier import last_words


def test_last_words():
    text = "хочу перенести встречу на"
    assert last_words(text, None) == text
    assert last_words(text, 2) == "встречу на"
    assert last_words(text, 10) == text
    assert last_words("", 3) == ""


def test_logit_finite_at_bounds():
    assert np.isfinite(logit([0.0, 1.0])).all()


def test_fusion_uses_informative_input():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    informative = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.15, 500), 0, 1)
    noise = rng.uniform(0, 1, 500)
    weights = fit_fusion(noise, informative, y)
    assert weights["b"] > abs(weights["a"])
    fused = apply_fusion(weights, noise, informative)
    assert ((fused >= 0.5) == y).mean() > 0.85
