"""Восстановить только размеченные 10 ч DUSHa из исходных parquet по времени сегментов."""

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from dusha_extract import SR, shard_files, to_16k

from semantic_vad.dusha import recording_id
from semantic_vad.paths import DUSHA_DIR, DUSHA_RAW_DIR


def extract(path, shard, by_call, root):
    written = 0
    with pq.ParquetFile(path) as parquet:
        row = 0
        for batch in parquet.iter_batches(batch_size=64, columns=["audio"]):
            for audio in batch.column(0):
                call = recording_id(path.name.split("-")[0], shard, row)
                row += 1
                if call not in by_call:
                    continue
                x, rate = sf.read(io.BytesIO(audio["bytes"].as_py()), dtype="float32")
                if x.ndim > 1:
                    x = x.mean(axis=1)
                x = to_16k(x, rate)
                for r in by_call[call]:
                    a, b = (int(r[k] * SR) for k in ("start", "end"))
                    # Silero в режиме return_seconds округляет до десятых долей секунды.
                    if not 0 <= a < min(len(x), b) or b > len(x) + SR // 20:
                        raise ValueError(f"неверные границы {r['seg_id']}")
                    dest = (root / r["wav"]).resolve()
                    if not dest.is_relative_to(root.resolve() / "vad_segments"):
                        raise ValueError(f"неожиданный путь {dest}")
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        tmp = dest.with_suffix(".tmp.wav")
                        sf.write(tmp, x[a:b], SR, subtype="PCM_16")
                        tmp.replace(dest)
                    written += 1
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DUSHA_DIR)
    parser.add_argument("--raw", type=Path, default=DUSHA_RAW_DIR)
    args = parser.parse_args()
    by_call = defaultdict(list)
    with (args.root / "manifest_10h.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_call[r["call_id"]].append(r)
    for split in ("train", "test"):
        for shard, path in shard_files(args.raw, split):
            print(path.name, extract(path, shard, by_call, args.root), flush=True)
    missing = sum(
        not (args.root / r["wav"]).is_file() for rows in by_call.values() for r in rows
    )
    if missing:
        raise SystemExit(f"не хватает {missing} WAV из manifest_10h.jsonl")


if __name__ == "__main__":
    main()
