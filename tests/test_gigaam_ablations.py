"""Проверки абляций без загрузки весов GigaAM."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from semantic_vad.gigaam_classifier import D_MODEL, EotClassifier, pool_frames
from semantic_vad.paths import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import ablate_gigaam as ab
from train_dusha import eot_state, restore_eot_state


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("mean_max", [-2, 1, -1, 4]),
        ("mean", [-2, 1, -2, 1]),
        ("max", [-1, 4, -1, 4]),
        ("attention", [-2, 1, -2, 1]),
    ],
)
def test_pooling_ignores_padding(mode, expected):
    enc = torch.tensor([[[-1.0, -2], [-3, 4], [500, 500]]] * 2, requires_grad=True)
    query = torch.zeros(2, requires_grad=True)
    out = pool_frames(enc, torch.tensor([2, 0]), mode, query)
    assert out.tolist() == [expected, [0] * 4]
    out.sum().backward()
    assert torch.all(enc.grad[:, 2] == 0)
    if mode == "attention":
        assert query.grad.abs().sum() > 0


def test_restore_attention_and_legacy_checkpoints():
    enc = torch.randn(2, 3, D_MODEL)
    length = torch.tensor([3, 2])
    clf = EotClassifier(nn.Identity(), n_classes=4).eval()
    legacy = eot_state(clf, "4class", 0.1)
    legacy.pop("pooling", None)
    reference = clf.head_from_frames(enc, length)
    clf.set_pooling("attention")
    with torch.no_grad():
        clf.query.normal_()
    restored = EotClassifier(nn.Identity(), n_classes=4).eval()
    restore_eot_state(restored, eot_state(clf, "4class", 0.1))
    torch.testing.assert_close(
        restored.head_from_frames(enc, length), clf.head_from_frames(enc, length)
    )
    restore_eot_state(restored, legacy)
    torch.testing.assert_close(restored.head_from_frames(enc, length), reference)


def test_same_order_with_partial_batch():
    train = [(torch.ones(i + 1), i, torch.tensor([1])) for i in range(13)]
    args = SimpleNamespace(batch=4, seed=42)
    a, b = ab.TrainBatches(train, args), ab.TrainBatches(train, args)
    for _ in range(2):
        order = [batch[2].tolist() for batch in a]
        torch.rand(100)
        assert order == [batch[2].tolist() for batch in b]
        assert sorted(i for batch in order for i in batch) == list(range(13))


def test_no_cross_split_calls():
    rows = [{"call_id": "x", "split": s} for s in ("train", "val")]
    with pytest.raises(ValueError, match="звонок"):
        ab.split_rows(rows, (1, 1))


def test_crop_before_encoding_keep_short_predictions():
    waves = [torch.arange(n) for n in (16000, 32000, 64001)]
    calls = []

    def infer(chunk):
        calls.append([(len(w), int(w[0]), int(w[-1])) for w in chunk])
        return np.ones(len(chunk))

    p = dict(ab.predict_windows(waves, np.zeros(3), infer))
    assert calls == [
        [(16000, 16000, 31999), (16000, 48001, 64000)],
        [(32000, 32001, 64000)],
        [(64000, 1, 64000)],
    ]
    assert p["last_8s"].tolist() == [0, 0, 0]
    assert p["last_2s"].tolist() == [0, 0, 1]


def test_select_epoch_by_dev_auc_and_stop_after_patience(monkeypatch, tmp_path):
    auc = iter([0.6, 0.8, 0.8, 0.7, 0.9])
    monkeypatch.setattr(ab, "fit", lambda *_: [(1.0, 0.0)] * 5)
    monkeypatch.setattr(ab, "predict", lambda *_: np.eye(4)[:2])
    monkeypatch.setattr(ab, "roc_auc_score", lambda *_: next(auc))
    dev = [(torch.zeros(1), i, None) for i in (0, 1)]
    epoch = ab.select_epoch(None, [], dev, SimpleNamespace(patience=2), tmp_path, "dev")
    assert epoch == 2
    assert next(auc) == 0.9


def test_crossval_restores_and_holds_out_whole_calls(monkeypatch, tmp_path):
    groups = np.repeat(np.arange(8), 2)
    train = [(i, i % 2, None) for i in range(len(groups))]
    held = []

    def fit(clf, rows, args):
        assert not clf
        clf.update(groups[i] for i, _, _ in rows)
        return range(ab.CV_EPOCHS)

    def predict(clf, waves, args):
        assert not clf.intersection(groups[waves])
        held.extend(waves)
        return {"mean": np.array(waves)[:, None]}

    torch.save({}, tmp_path / "pretrain.pt")
    monkeypatch.setattr(ab, "restore_eot_state", lambda clf, state: clf.clear())
    monkeypatch.setattr(ab, "fit", fit)
    monkeypatch.setattr(ab, "predict_domain", predict)
    ab.cross_validate(set(), None, tmp_path, (train, None, groups, None))
    with np.load(tmp_path / "crossval.npz") as result:
        assert sorted(held) == np.repeat(np.arange(len(groups)), ab.CV_EPOCHS).tolist()
        assert (result["mean"] == np.arange(len(groups))).all()
        assert np.unique(result["folds"]).size == 4


def test_paired_scores_use_complete_and_preserve_short_clips(monkeypatch):
    import score_gigaam_ablations as scores

    monkeypatch.setattr(scores, "RUNS", ["base", "mean"])
    monkeypatch.setattr(scores, "WINDOWS", [1])
    y = np.array([0, 1, 0, 1, 0, 1])
    pred = np.tile(np.eye(4)[y], (3, 1, 1))
    gold = pred[:, :, 0]
    lengths = np.repeat([8000, 32000, 160000], 2)
    d = {
        "base": pred,
        "mean": pred[:, ::-1],
        "last_1s": pred.copy(),
        "predictions_calls": np.repeat(np.arange(3), 2),
        "predictions_y": y,
        "transfer_y": 1 - y,
        "predictions_lengths": lengths,
        "transfer_lengths": lengths,
        "base_last_8s": gold,
        "mean_last_8s": 1 - gold,
        "base_full": gold,
        "base_last_1s": gold,
        "crossval_y": 1 - y,
        "crossval_folds": np.repeat(np.arange(3), 2),
        "cv_base": gold[:, None],
        "cv_mean": 1 - gold[:, None],
        "cv_last_1s": gold[:, None],
    }
    out = scores.report(d)["scores"]
    assert out["mean"]["delta_auc"]["point"] == -1
    assert out["base"]["smart_accuracy"] == 1
    assert out["mean"]["cv_auc"] == [0]
    assert out["last_1s"]["predictions_cropped"]["n"] == 4
    d["last_1s"][0, 0, 0] = 0.9
    with pytest.raises(ValueError, match="коротких"):
        scores.report(d)
