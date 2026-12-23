import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from text_hybrid_our_data import (  # noqa: E402
    KEYS,
    call_weights,
    compare,
    cross_fuse,
    dev_split,
    folds,
    make_text,
    run_config,
    weighted_metrics,
)

from semantic_vad import metrics  # noqa: E402
from semantic_vad.domain import behavior_label  # noqa: E402

ROW = {
    "target": "[client, 1.0 с] Алло, здравствуйте.",
    "context": ["[operator, 0.4 с] Да?"],
    "after": ["[client, 2.0 с] СЕКРЕТ"],
}


def test_text_has_no_prefix_punctuation_or_future():
    assert make_text(ROW, "norm") == "алло здравствуйте"
    assert make_text(ROW, "punct") == "Алло, здравствуйте."
    assert make_text(ROW, "context") == "да [SEP] алло здравствуйте"


def test_weighted_metrics_match_resampling():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.round(rng.random(200), 1)  # много связей
    w = rng.integers(0, 3, (5, 200)).astype(float)
    got = weighted_metrics(p, y, w)
    for row, counts in zip(got, w, strict=True):
        idx = np.repeat(np.arange(200), counts.astype(int))
        m = metrics.binary_metrics(p[idx], y[idx])
        fcr = (p[idx][y[idx] == 0] >= 0.5).mean()
        want = [m["accuracy"], m["roc_auc"], m["f1_complete"], fcr]
        assert row == pytest.approx(want)


def test_call_weights_keep_calls_whole():
    calls = np.array(["a", "a", "b", "c", "c"])
    w = call_weights(calls, 50)
    assert (w[0] == 1).all()
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 3] == w[:, 4]).all()


def test_fusion_is_out_of_fold_by_call():
    calls = np.repeat(np.arange(20), 10)
    splits = folds(calls)
    for fit, held in splits:
        assert not set(calls[fit]) & set(calls[held])
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    noise_a, noise_t = rng.random(200), np.clip(rng.random(200) * 0.6 + 0.4 * y, 0, 1)
    fused, _ = cross_fuse(noise_a, noise_t, y, splits)
    # смена меток отложенного фолда не меняет его предсказания
    y2 = y.copy()
    y2[splits[0][1]] = 1 - y2[splits[0][1]]
    fused2, _ = cross_fuse(noise_a, noise_t, y2, splits)
    assert fused[splits[0][1]] == pytest.approx(fused2[splits[0][1]])


def test_compare_same_model_is_zero():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.6, 0.4])
    d = compare([p], [p], y, call_weights(np.arange(4), 100))
    assert all(d[k]["point"] == 0 and d[k]["ci_high"] == 0 for k in KEYS)


def test_behavior_label():
    row = {"role": "spk0", "next_role": "spk1", "gap_after": 0.3}
    assert behavior_label(row) == 1
    assert behavior_label(row | {"next_role": "spk0"}) == 0
    assert behavior_label(row | {"next_role": None, "gap_after": None}) is None
    assert behavior_label(row | {"gap_after": -0.2}) is None


def test_dev_split_keeps_calls_apart():
    rows = [{"call_id": f"c{i // 3}", "i": i} for i in range(300)]
    fit, dev = dev_split(rows)
    assert not {r["call_id"] for r in fit} & {r["call_id"] for r in dev}
    assert len(fit) + len(dev) == 300 and len(dev) == 30
    assert dev_split(rows) == (fit, dev)


def test_run_config_describes_start_weights():
    dusha = run_config("dusha", "tiny2", "norm", 1)
    domain = run_config("domain", "tiny2", "norm", 1)
    assert dusha["init"] == "rubert-tiny2"
    assert domain["init"] == "text_dusha_tiny2_norm_s1"
    assert (dusha["epochs"], dusha["batch"], dusha["patience"]) == (10, 32, 3)
