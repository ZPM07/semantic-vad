"""Тесты загрузки/аудита/сплитов rus-подвыборки Smart Turn."""

import hashlib
from io import BytesIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from semantic_vad import data


def make_wav(seconds=1.0, sr=16000, freq=440, ch=1) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    tone = 0.3 * np.sin(2 * np.pi * freq * t)
    if ch > 1:
        tone = np.stack([tone] * ch, axis=1)
    buf = BytesIO()
    sf.write(buf, tone.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def make_parquet(path, rows):
    table = pa.table(
        {
            "id": pa.array([r["id"] for r in rows], pa.string()),
            "audio": pa.array([{"bytes": r["audio"], "path": "a.wav"} for r in rows]),
            "language": pa.array(["rus"] * len(rows), pa.string()),
            "endpoint_bool": pa.array([r["label"] == 1 for r in rows], pa.bool_()),
            "midfiller": pa.array(
                [r.get("midfiller", False) for r in rows], pa.bool_()
            ),
            "endfiller": pa.array(
                [r.get("endfiller", False) for r in rows], pa.bool_()
            ),
            "synthetic": pa.array([True] * len(rows), pa.bool_()),
            "dataset": pa.array(["fake"] * len(rows), pa.string()),
        }
    )
    pq.write_table(table, path)


def make_split(dirpath, rows, parts=2):
    dirpath.mkdir(parents=True, exist_ok=True)
    for i in range(parts):
        make_parquet(dirpath / f"part-{i}.parquet", rows[i::parts])


def rows_of(n, label_every=2, mid_every=3):
    rows = []
    for i in range(n):
        rows.append(
            {
                "id": f"row-{i}",
                "audio": make_wav(seconds=0.2 + 0.05 * (i % 5), freq=300 + 50 * i),
                "label": 1 if i % label_every == 0 else 0,
                "midfiller": i % mid_every == 0,
                "endfiller": i % 7 == 0,
            }
        )
    return rows


def test_load_rus_split_decodes_labels(tmp_path):
    rows = rows_of(10)
    make_split(tmp_path / "rus", rows)
    got = data.load_rus_split(tmp_path / "rus")
    assert len(got) == 10
    by_id = {r.id: r for r in got}
    assert by_id["row-0"].label == 1
    assert by_id["row-1"].label == 0
    assert by_id["row-0"].midfiller is True
    assert by_id["row-2"].midfiller is False
    assert {r.id for r in got} == {f"row-{i}" for i in range(10)}


def test_load_rejects_non_16k(tmp_path):
    rows = [{"id": "bad", "audio": make_wav(sr=8000), "label": 1}]
    make_split(tmp_path / "rus", rows, parts=1)
    with pytest.raises(ValueError, match="16000"):
        data.load_rus_split(tmp_path / "rus")


def test_load_rejects_stereo(tmp_path):
    rows = [{"id": "bad", "audio": make_wav(ch=2), "label": 0}]
    make_split(tmp_path / "rus", rows, parts=1)
    with pytest.raises(ValueError, match="моно"):
        data.load_rus_split(tmp_path / "rus")


def test_pcm_sha_identifies_same_audio_across_containers():
    wav = 0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)
    a = (np.clip(wav, -1, 1) * 32767).astype("<i2")
    assert data.pcm_sha256(wav) == hashlib.sha256(a.tobytes()).hexdigest()
    other = 0.3 * np.sin(2 * np.pi * 441 * np.arange(16000) / 16000).astype(np.float32)
    assert data.pcm_sha256(wav) != data.pcm_sha256(other)


def test_dedup_removes_audio_repeats_into_test(tmp_path):
    shared = make_wav(seconds=1.0, freq=440)
    train = [
        {"id": "t-dup", "audio": shared, "label": 1},
        {"id": "t-uniq", "audio": make_wav(seconds=0.5, freq=700), "label": 0},
    ]
    test = [{"id": "e-dup", "audio": shared, "label": 1}]
    make_split(tmp_path / "train", train, parts=1)
    make_split(tmp_path / "test", test, parts=1)
    tr = data.load_rus_split(tmp_path / "train")
    te = data.load_rus_split(tmp_path / "test")
    kept, removed = data.dedup_against(tr, te)
    assert [r.id for r in kept] == ["t-uniq"]
    assert [r.id for r in removed] == ["t-dup"]


def test_stratified_split_deterministic_balanced():
    rows = [
        data.SnippetRow(
            id=r["id"],
            audio=b"",
            label=r["label"],
            midfiller=r["midfiller"],
            endfiller=r["endfiller"],
            dataset="fake",
        )
        for r in rows_of(200)
    ]
    train, val = data.stratified_split(rows, seed=42, val_frac=0.1)
    train2, val2 = data.stratified_split(rows, seed=42, val_frac=0.1)
    assert [r.id for r in val] == [r.id for r in val2]
    assert len(val) == 20
    assert {r.id for r in train} & {r.id for r in val} == set()
    frac_train = np.mean([r.label for r in train])
    frac_val = np.mean([r.label for r in val])
    assert abs(frac_train - frac_val) < 0.05
    frac_train = np.mean([r.midfiller for r in train])
    frac_val = np.mean([r.midfiller for r in val])
    assert abs(frac_train - frac_val) < 0.05


def test_audit_reports_leaks(tmp_path):
    shared = make_wav(seconds=1.0, freq=440)
    train = [
        {"id": "t1", "audio": shared, "label": 1},
        {"id": "t2", "audio": make_wav(0.5, freq=700), "label": 0},
    ]
    test = [
        {"id": "e1", "audio": shared, "label": 0},
        {"id": "e2", "audio": make_wav(0.7, freq=500), "label": 1},
    ]
    make_split(tmp_path / "train", train, parts=1)
    make_split(tmp_path / "test", test, parts=1)
    report = data.audit(
        data.load_rus_split(tmp_path / "train"), data.load_rus_split(tmp_path / "test")
    )
    assert report["n_train"] == 2
    assert report["n_test"] == 2
    assert report["cross_split_audio_leaks"] == 1
