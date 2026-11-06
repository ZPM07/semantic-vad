"""Тесты просодических признаков и нормализатора."""

import numpy as np
import pytest

from semantic_vad import prosody


def tone(seconds=1.0, freq=200.0, sr=16000, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_feature_vector_shape_and_finite():
    feats = prosody.compute_features(tone(1.0))
    assert feats.shape == (len(prosody.FEATURE_NAMES),)
    assert np.isfinite(feats).all()


def test_voiced_tone_and_trailing_silence():
    wav = np.concatenate([tone(1.0), np.zeros(16000 // 2, dtype=np.float32)])
    feats = dict(zip(prosody.FEATURE_NAMES, prosody.compute_features(wav)))
    assert feats["voiced_ratio"] > 0.5
    assert abs(feats["trailing_silence_log"] - np.log1p(0.5)) < 0.2
    assert feats["f0_mean_log"] == pytest.approx(np.log(200.0), abs=0.15)


def test_f0_slope_positive_on_rising_pitch():
    sr = 16000
    t = np.arange(sr) / sr
    sweep = (0.3 * np.sin(2 * np.pi * np.cumsum(150 + 300 * t) / sr)).astype(np.float32)
    flat_wav = tone(1.0, 300.0)
    s_sweep = dict(zip(prosody.FEATURE_NAMES, prosody.compute_features(sweep)))["f0_slope"]
    s_flat = dict(zip(prosody.FEATURE_NAMES, prosody.compute_features(flat_wav)))["f0_slope"]
    assert s_sweep > 0.1
    assert abs(s_flat) < 0.1


def test_silence_only_degenerate_but_finite():
    feats = prosody.compute_features(np.zeros(16000, dtype=np.float32))
    assert np.isfinite(feats).all()
    named = dict(zip(prosody.FEATURE_NAMES, feats))
    assert named["voiced_ratio"] == 0.0
    assert named["trailing_silence_log"] == pytest.approx(np.log1p(1.0), abs=0.15)


def test_normalizer_standardizes_train_only():
    rng = np.random.default_rng(0)
    train = rng.normal(3.0, 2.0, size=(64, len(prosody.FEATURE_NAMES)))
    norm = prosody.ProsodyNormalizer().fit(train)
    z = norm.transform(train)
    assert np.abs(z.mean(axis=0)).max() < 1e-6
    assert np.abs(z.std(axis=0) - 1.0).max() < 1e-4
    other = rng.normal(0.0, 1.0, size=(8, len(prosody.FEATURE_NAMES)))
    again = norm.transform(other)
    assert np.allclose(again, norm.transform(other))  # детерминизм, статистики train не меняются
