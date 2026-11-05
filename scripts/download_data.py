"""Download Smart Turn v3.2 data, keeping only the Russian subset.

Usage: python scripts/download_data.py [test|train] [--keep-full]
Each downloaded parquet is filtered to language == 'rus'; the Russian rows go
to data/smart_turn_v3.2_{split}_rus/part-*.parquet and the full file is deleted
(unless --keep-full). Resumable: a source file whose part already exists is
skipped entirely.
"""
import argparse, json, sys, urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as pads

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co"
LANG = "rus"  # keep only Russian audio
SPLITS = {
    "test": ("pipecat-ai/smart-turn-data-v3.2-test", "smart_turn_v3.2_test"),
    "train": ("pipecat-ai/smart-turn-data-v3.2-train", "smart_turn_v3.2_train"),
}

def hf_list(repo: str, kind: str = "datasets", rev: str = "main") -> list[dict]:
    url = f"{BASE}/api/{kind}/{repo}/tree/{rev}?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})  # HF rejects the default python UA
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)

def download(repo: str, src: str, dst: Path, expected: int, kind: str = "datasets",
             rev: str = "main") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    have = dst.stat().st_size if dst.exists() else 0
    if have == expected:
        return
    if have > expected:
        dst.unlink()
        have = 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if have:
        headers["Range"] = f"bytes={have}-"
    # для модельных репозиториев маршрут /models/.../resolve отдаёт 404 — резолвим без префикса
    prefix = "datasets/" if kind == "datasets" else ""
    req = urllib.request.Request(
        f"{BASE}/{prefix}{repo}/resolve/{rev}/{src}", headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r, dst.open("ab") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if dst.stat().st_size != expected:
        raise IOError(f"size mismatch for {src}: {dst.stat().st_size} != {expected}")

def keep_russian(full: Path, rus_dir: Path, schema: pa.Schema) -> Path:
    """Filter language == LANG from a downloaded file into a part parquet."""
    part = rus_dir / f"part-{full.stem}.parquet"
    if part.exists():
        return part
    table = pads.dataset(full, format="parquet").to_table(
        filter=pads.field("language") == LANG)
    table = table.cast(schema) if table.schema != schema else table
    pq.write_table(table, part)
    return part

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="test", choices=SPLITS,
                    help="what to download (default: test)")
    ap.add_argument("--keep-full", action="store_true",
                    help="keep the full multi-language parquets after extraction")
    args = ap.parse_args()
    repo, folder = SPLITS[args.split]
    out = PROJECT_ROOT / "data" / folder
    rus_dir = PROJECT_ROOT / "data" / f"{folder}_{LANG}"
    rus_dir.mkdir(parents=True, exist_ok=True)

    files = [(x["path"], x["size"]) for x in hf_list(repo)
             if x["type"] == "file" and x["path"].endswith(".parquet")]
    print(f"{repo}: {len(files)} files, {sum(s for _, s in files) / 2**30:.2f} GiB -> rus only in {rus_dir}")

    schema = None
    for src, size in files:
        part = rus_dir / f"part-{Path(src).stem}.parquet"
        if part.exists():
            print(f"[{src}] rus part exists, skip")
            continue
        full = out / Path(src).name
        print(f"[{src}] {size / 2**20:.1f} MB", flush=True)
        download(repo, src, full, size)
        if schema is None:
            schema = pq.read_schema(full)
        part = keep_russian(full, rus_dir, schema)
        print(f"    rus rows: {pq.read_metadata(part).num_rows}", flush=True)
        if not args.keep_full:
            full.unlink()
    parts = sorted(rus_dir.glob("part-*.parquet"))
    total = sum(pq.read_metadata(p).num_rows for p in parts)
    print(f"ALL DONE: {len(parts)} parts, {total} rus rows -> {rus_dir}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
