"""Проверки абляций без загрузки весов GigaAM."""

import sys

import numpy as np
import pytest
import torch
from torch import nn

from semantic_vad.gigaam_classifier import D_MODEL, EotClassifier, pool_frames
from semantic_vad.paths import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablate_gigaam import (
    RUNS,
    TrainBatches,
    predict_windows,
    split_rows,
    summarize,
)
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


def test_same_initial_head_and_checkpoint_round_trip():
    enc = torch.randn(2, 3, D_MODEL)
    lengths = torch.tensor([3, 2])
    torch.manual_seed(7)
    original = EotClassifier(nn.Identity(), n_classes=4).eval()
    legacy = eot_state(original, "4class", 0.1)
    legacy.pop("pooling")
    torch.manual_seed(7)
    attn = EotClassifier(nn.Identity(), n_classes=4, pooling="attention").eval()
    for a, b in zip(original.mlp.parameters(), attn.mlp.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    with torch.no_grad():
        attn.query.normal_()
    restored = EotClassifier(nn.Identity(), n_classes=4).eval()
    restore_eot_state(restored, eot_state(attn, "4class", 0.1))
    assert restored.pooling == "attention"
    torch.testing.assert_close(
        restored.head_from_frames(enc, lengths), attn.head_from_frames(enc, lengths)
    )
    restore_eot_state(restored, legacy)
    assert restored.pooling == "mean_max" and restored.query is None
    torch.testing.assert_close(
        restored.head_from_frames(enc, lengths), original.head_from_frames(enc, lengths)
    )


def test_matched_schedule_and_factors():
    assert RUNS["base"] == ("mean_max", 0.3)
    assert RUNS["ce_only"] == ("mean_max", 0.0)
    assert all(RUNS[m] == (m, 0.3) for m in ("mean", "max", "attention"))
    train = [(torch.ones(i + 1), i, torch.tensor([1])) for i in range(13)]
    batches = TrainBatches(train, 4, 42)
    other = TrainBatches(train, 4, 42)
    for _ in range(2):
        order = [y.tolist() for _, _, y, _, _ in batches]
        torch.rand(100)
        assert order == [y.tolist() for _, _, y, _, _ in other]
        assert sorted(i for b in order for i in b) == list(range(13))


def test_no_cross_split_calls():
    rows = [
        {"call_id": "x", "split": split, "seg_id": i, "wav": str(i)}
        for i, split in enumerate(("train", "val"))
    ]
    with pytest.raises(ValueError, match="звонок"):
        split_rows(rows)


def test_cut_raw_suffix_keep_short_predictions_and_measure_only_changed():
    waves = [torch.arange(n) for n in (16000, 32000, 64001)]
    base = np.array([[0.8, 0.2, 0, 0], [0.2, 0.8, 0, 0], [0.9, 0.1, 0, 0]])
    calls = []

    def infer(chunk):
        calls.append([(len(w), int(w[0]), int(w[-1])) for w in chunk])
        return np.tile([0.1, 0.9, 0, 0], (len(chunk), 1))

    preds = {"base": base, **dict(predict_windows(waves, base, infer))}
    assert calls == [
        [(16000, 16000, 31999), (16000, 48001, 64000)],
        [(32000, 32001, 64000)],
        [(64000, 1, 64000)],
    ]
    np.testing.assert_array_equal(preds["last_8s"], base)
    np.testing.assert_array_equal(preds["last_2s"][:2], base[:2])
    summary = summarize(
        preds,
        np.array([0, 1, 0]),
        np.array(["a", "a", "b"]),
        np.array(list(map(len, waves))),
    )
    assert summary["base"]["auc"] == 1
    assert summary["last_1s"]["cropped"]["auc_window"] == 0.5
    assert summary["last_2s"]["cropped"]["auc_window"] is None
    assert summary["last_8s"]["cropped"]["n"] == 0
    assert summary["last_8s"]["delta_auc"] == 0


def test_dev_excludes_whole_calls_and_is_reproducible():
    from ablate_gigaam import domain_dev

    rows = [{"call_id": f"call_{i // 5}"} for i in range(80)]
    fit, dev = domain_dev(rows)
    assert set(fit) | set(dev) == set(range(80))
    assert not {rows[i]["call_id"] for i in fit} & {rows[i]["call_id"] for i in dev}
    np.testing.assert_array_equal(domain_dev(rows)[1], dev)


def test_ctc_coverage_accounts_for_repeated_characters():
    from types import SimpleNamespace

    from ablate_gigaam import ctc_coverage

    backbone = SimpleNamespace(
        preprocessor=SimpleNamespace(out_len=lambda x: x),
        encoder=SimpleNamespace(
            pre_encode=SimpleNamespace(calc_output_length=lambda x: x)
        ),
    )
    # Два кадра вмещают «аб», но для «аа» нужен ещё один кадр blank.
    train = [(torch.zeros(2), 0, torch.tensor(t)) for t in ([], [1, 2], [1, 1])]
    assert ctc_coverage(backbone, train) == {"empty": 1, "too_long": 1, "alignable": 1}


def test_select_epoch_by_dev_metric_and_stop_after_patience(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    import ablate_gigaam as module

    def fake_fit(*_):
        for epoch in range(1, 10):
            yield {"epoch": epoch}

    n = iter([0.6, 0.8, 0.8, 0.7, 0.9])
    monkeypatch.setattr(module, "fit", fake_fit)
    monkeypatch.setattr(module, "predict", lambda *_: np.eye(4)[:2])
    monkeypatch.setattr(module, "auc", lambda *_: next(n))
    args = SimpleNamespace(device="cpu", batch=2, patience=2)
    dev = [(torch.zeros(1), i, None) for i in (0, 1)]
    epoch = module.select_epoch(None, [], dev, args, tmp_path, "dev", "auc")
    assert epoch == 2
    assert len(json.loads((tmp_path / "dev.json").read_text())["history"]) == 4


def test_reject_incomplete_manifest_and_incompatible_restart(tmp_path):
    import json

    from ablate_gigaam import check_config, load_corpus

    path = tmp_path / "manifest.jsonl"
    rows = [
        {"seg_id": i, "wav": str(i), "split": s, "call_id": i}
        for i, s in enumerate(("train", "val"))
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="train/val"):
        load_corpus(path, (2, 1), [])
    with pytest.raises(FileNotFoundError, match="WAV"):
        load_corpus(path, (1, 1), [])
    settings = tmp_path / "settings.json"
    check_config(settings, {"seed": 1})
    check_config(settings, {"seed": 1})
    with pytest.raises(ValueError, match="несовместимый"):
        check_config(settings, {"seed": 2})


def test_grouped_auc_matches_whole_call_resampling_with_ties():
    from score_gigaam_ablations import grouped_auc
    from sklearn.metrics import roc_auc_score

    labels = np.array([0, 0, 1, 3, 0, 2])
    p = np.array([0.6, 0.8, 0.6, 0.1, 0.1, 0.2])
    calls = np.array([0, 0, 1, 1, 1, 2])
    counts = np.array([[1, 1, 1], [1, 2, 0], [0, 1, 2], [3, 0, 0]])
    aucs = grouped_auc(labels, p, calls, counts)
    for i, count in enumerate(counts[:-1]):
        indices = np.repeat(np.arange(len(p)), count[calls])
        assert aucs[i] == pytest.approx(roc_auc_score(labels[indices] == 0, p[indices]))
    assert np.isnan(aucs[-1])


def test_restore_recording_and_slice_by_manifest(tmp_path):
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    from restore_dusha_10h import extract

    x = np.arange(16000, dtype=np.int16)
    buf = io.BytesIO()
    sf.write(buf, x, 16000, format="WAV")
    path = tmp_path / "train-00003-of-00048.parquet"
    rows = [{"bytes": b"unused"}, {"bytes": buf.getvalue()}]
    pq.write_table(pa.table({"audio": rows}), path)
    segment = {"wav": "vad_segments/a.wav", "start": 0.1, "end": 0.4}
    by_call = {"train-s03-r000001": [segment]}
    assert extract(path, 3, by_call, tmp_path) == 1
    audio, rate = sf.read(tmp_path / segment["wav"], dtype="int16")
    assert rate == 16000
    np.testing.assert_array_equal(audio, x[1600:6400])


def test_restore_infobay_by_label_and_speaker_not_row_order(tmp_path):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    from restore_domain import infobay_channels

    features = {"label": {"names": ["Sample - 01", "Sample - 02"]}}
    meta = {"huggingface": json.dumps({"info": {"features": features}})}
    path = tmp_path / "input.parquet"
    rows = [
        {"bytes": b"first", "path": "SPEAKER_01.wav"},
        {"bytes": b"second", "path": "SPEAKER_00.wav"},
    ]
    table = pa.table({"label": [1, 0], "audio": rows})
    pq.write_table(table.replace_schema_metadata(meta), path)
    channels = infobay_channels(path, tmp_path)
    assert channels["ib_Sample_-_02", "spk1"][0].read_bytes() == b"first"
    assert channels["ib_Sample_-_01", "spk0"][0].read_bytes() == b"second"


def test_smart_turn_positive_class_and_fixed_threshold():
    from transfer_gigaam_ablations import score_windows

    labels = np.array([0, 1, 0, 1])
    lengths = np.array([3, 5, 9, 10]) * 16000
    scores = {
        "full": np.array([0.1, 0.5, 0.2, 0.8]),
        "last_8s": np.array([0.1, 0.5, 0.9, 0.4]),
    }
    result = score_windows(scores, labels, lengths)
    assert result["full"]["accuracy"] == 1
    assert result["last_8s"]["accuracy"] == 0.5
    assert result["last_8s"]["cropped"] == {"n": 2, "auc_full": 1.0, "auc_window": 0.0}
