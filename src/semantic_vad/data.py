"""Загрузка, аудит и сплиты русской подвыборки бенчмарка Smart Turn."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

SAMPLE_RATE = 16000


@dataclass
class SnippetRow:
    id: str
    audio: bytes
    label: int  # 1 = complete (endpoint_bool), 0 = incomplete
    midfiller: bool
    endfiller: bool
    dataset: str


def decode_wav(blob: bytes) -> np.ndarray:
    """WAV-байты → float32-моно 16 кГц; иначе ValueError."""
    wav, sr = sf.read(BytesIO(blob), dtype="float32")
    if wav.ndim != 1:
        raise ValueError(f"ожидалось моно, найдено каналов: {wav.shape[1]}")
    if sr != SAMPLE_RATE:
        raise ValueError(f"ожидалась частота {SAMPLE_RATE}, найдена {sr}")
    return wav


def pcm_sha256(wav: np.ndarray) -> str:
    """Хеш по PCM-отсчётам (int16), не по контейнеру — ловит и перекодировки."""
    pcm = (np.clip(wav, -1.0, 1.0) * 32767).astype("<i2")
    return hashlib.sha256(pcm.tobytes()).hexdigest()


def load_rus_split(rus_dir: Path) -> list[SnippetRow]:
    """Все строки part-*.parquet; декодирование и валидация формата при загрузке."""
    rows: list[SnippetRow] = []
    for path in sorted(Path(rus_dir).glob("part-*.parquet")):
        table = pq.read_table(
            path,
            columns=[
                "id",
                "audio",
                "endpoint_bool",
                "midfiller",
                "endfiller",
                "dataset",
            ],
        )
        for rec in table.to_pylist():
            decode_wav(rec["audio"]["bytes"])
            rows.append(
                SnippetRow(
                    id=rec["id"],
                    audio=rec["audio"]["bytes"],
                    label=int(bool(rec["endpoint_bool"])),
                    midfiller=bool(rec["midfiller"]),
                    endfiller=bool(rec["endfiller"]),
                    dataset=rec["dataset"],
                )
            )
    return rows


def dedup_against(
    train: list[SnippetRow], test: list[SnippetRow]
) -> tuple[list[SnippetRow], list[SnippetRow]]:
    """Убирает из train строки, чей PCM встречается в test. Возвращает (kept, removed)."""
    test_hashes = {pcm_sha256(decode_wav(r.audio)) for r in test}
    kept, removed = [], []
    for row in train:
        if pcm_sha256(decode_wav(row.audio)) in test_hashes:
            removed.append(row)
        else:
            kept.append(row)
    return kept, removed


def _strata_key(row: SnippetRow) -> tuple[int, bool, bool]:
    return (row.label, row.midfiller, row.endfiller)


def stratified_split(
    rows: list[SnippetRow], seed: int = 42, val_frac: float = 0.1
) -> tuple[list[SnippetRow], list[SnippetRow]]:
    """Детерминированный сплит train/val, стратифицированный по (label, midfiller, endfiller).

    Квоты val на страте — методом наибольшего остатка, чтобы |val| == round(frac*N) точно.
    """
    rng = random.Random(seed)
    groups: dict[tuple, list[SnippetRow]] = {}
    for row in rows:
        groups.setdefault(_strata_key(row), []).append(row)
    for group in groups.values():
        rng.shuffle(group)

    target = int(round(val_frac * len(rows)))
    quotas = {key: val_frac * len(group) for key, group in groups.items()}
    base = {key: int(q) for key, q in quotas.items()}
    leftover = target - sum(base.values())
    by_rem = sorted(quotas, key=lambda k: quotas[k] - base[k], reverse=True)
    for key in by_rem[: max(leftover, 0)]:
        base[key] += 1

    val, train = [], []
    for key in sorted(groups):
        val.extend(groups[key][: base[key]])
        train.extend(groups[key][base[key] :])
    return train, val


def audit(train: list[SnippetRow], test: list[SnippetRow]) -> dict:
    """Сводка для data_audit.json: размеры, доли классов, страты, утечки."""

    def part(rows):
        wav_lens = [len(decode_wav(r.audio)) / SAMPLE_RATE for r in rows]
        return {
            "n": len(rows),
            "complete": int(sum(r.label for r in rows)),
            "incomplete": int(len(rows) - sum(r.label for r in rows)),
            "midfiller": int(sum(r.midfiller for r in rows)),
            "endfiller": int(sum(r.endfiller for r in rows)),
            "midfiller_label1": int(sum(r.midfiller and r.label == 1 for r in rows)),
            "endfiller_label0": int(sum(r.endfiller and r.label == 0 for r in rows)),
            "dur_s": {
                "min": min(wav_lens),
                "mean": float(np.mean(wav_lens)),
                "max": max(wav_lens),
                "over_8s": int(sum(w > 8 for w in wav_lens)),
            },
        }

    train_hashes = {pcm_sha256(decode_wav(r.audio)) for r in train}
    return {
        "n_train": len(train),
        "n_test": len(test),
        "train": part(train),
        "test": part(test),
        "cross_split_audio_leaks": sum(
            pcm_sha256(decode_wav(r.audio)) in train_hashes for r in test
        ),
    }
