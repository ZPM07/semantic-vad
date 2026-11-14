#!/usr/bin/env python3
"""Распаковка parquet-шардов DUSHa (HF-зеркало xbgoose/dusha) в WAV 16 кГц.

Структура выхода (data/dusha):
- wav16k/<split>/<id>.wav   — по одной дорожке на запись (моно, PCM_16);
- meta/<split>_s<NN>.jsonl  — {id, emotion, duration_s} по шарду.

Идемпотентно: готовые wav и meta пропускаются, можно перезапускать.
Запуск: uv run scripts/dusha_extract.py [--splits train,test] [--limit-rows N]
"""

import argparse
import io
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import torch

from semantic_vad.dusha import recording_id
from semantic_vad.paths import DUSHA_DIR, DUSHA_RAW_DIR

SR = 16000
SHARD_RE = re.compile(r"^(train|test)-(\d+)-of-")


def to_16k(x, sr):
    """Ресемплинг до 16 кГц (линейная интерполяция, как в ките); при sr==SR — нет-оп."""
    if sr == SR:
        return x
    t = torch.from_numpy(x)[None, None]
    t = torch.nn.functional.interpolate(t, size=round(x.size * SR / sr), mode="linear")
    return t[0, 0].numpy()


def shard_files(raw_dir: Path, split: str) -> list[tuple[int, Path]]:
    out = []
    for p in sorted((raw_dir / "data").glob(f"{split}-*.parquet")):
        m = SHARD_RE.match(p.name)
        if m:
            out.append((int(m.group(2)), p))
    return out


def extract_shard(shard_idx: int, path: Path, out_root: Path, limit_rows: int) -> int:
    split = path.name.split("-")[0]
    meta_path = out_root / "meta" / f"{split}_s{shard_idx:02d}.jsonl"
    if meta_path.is_file():
        print(f"{path.name}: meta уже есть, пропуск", flush=True)
        return 0
    wav_dir = out_root / "wav16k" / split
    wav_dir.mkdir(parents=True, exist_ok=True)
    (out_root / "meta").mkdir(parents=True, exist_ok=True)
    rows_written = 0
    with open(meta_path.with_suffix(".tmp"), "w", encoding="utf-8") as meta_out:
        pf = pq.ParquetFile(path)
        row_idx = -1
        for batch in pf.iter_batches(batch_size=64, columns=["audio", "emotion"]):
            for rec in batch.to_pylist():
                row_idx += 1
                if limit_rows and row_idx >= limit_rows:
                    break
                rid = recording_id(split, shard_idx, row_idx)
                wav_path = wav_dir / f"{rid}.wav"
                y, sr = sf.read(io.BytesIO(rec["audio"]["bytes"]), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                y = to_16k(y, sr)
                if not wav_path.is_file():
                    sf.write(wav_path, y, SR, subtype="PCM_16")
                meta_out.write(
                    json.dumps(
                        {
                            "id": rid,
                            "emotion": rec.get("emotion"),
                            "duration_s": round(len(y) / SR, 3),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                rows_written += 1
            if limit_rows and row_idx >= limit_rows:
                break
    meta_path.with_suffix(".tmp").rename(meta_path)
    print(f"{path.name}: {rows_written} записей", flush=True)
    return rows_written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=DUSHA_RAW_DIR)
    ap.add_argument("--out", type=Path, default=DUSHA_DIR)
    ap.add_argument("--splits", default="train,test")
    ap.add_argument("--limit-rows", type=int, default=0, help="строк на шард (смоук)")
    args = ap.parse_args()

    total = 0
    for split in args.splits.split(","):
        shards = shard_files(args.raw, split)
        if not shards:
            print(f"{split}: шардов в {args.raw / 'data'} нет — пропуск", flush=True)
            continue
        for shard_idx, path in shards:
            total += extract_shard(shard_idx, path, args.out, args.limit_rows)
    print(f"готово, записей: {total}")


if __name__ == "__main__":
    main()
