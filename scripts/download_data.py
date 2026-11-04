"""Download Smart Turn v3.2 data (test split or train split) into data/.

Usage: python scripts/download_data.py [test|train] [--repo <hf-dataset>]
Resumable: re-run resumes partial files; files are verified by exact size.
"""
import argparse, json, sys, urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co"
SPLITS = {
    "test": ("pipecat-ai/smart-turn-data-v3.2-test", "smart_turn_v3.2_test"),
    "train": ("pipecat-ai/smart-turn-data-v3.2-train", "smart_turn_v3.2_train"),
}

def hf_list(repo: str) -> list[dict]:
    url = f"{BASE}/api/datasets/{repo}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})  # HF rejects the default python UA
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)

def download(repo: str, src: str, dst: Path, expected: int) -> None:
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
    req = urllib.request.Request(
        f"{BASE}/datasets/{repo}/resolve/main/{src}", headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r, dst.open("ab") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if dst.stat().st_size != expected:
        raise IOError(f"size mismatch for {src}: {dst.stat().st_size} != {expected}")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="test", choices=SPLITS,
                    help="what to download (default: test)")
    ap.add_argument("--repo", default=None, help="override the HF dataset repo")
    ap.add_argument("--out", default=None, help="override the output directory")
    args = ap.parse_args()
    repo, folder = SPLITS[args.split]
    repo = args.repo or repo
    out = Path(args.out) if args.out else PROJECT_ROOT / "data" / folder
    files = [(x["path"], x["size"]) for x in hf_list(repo)
             if x["type"] == "file" and x["path"].endswith(".parquet")]
    print(f"{repo}: {len(files)} files, {sum(s for _, s in files) / 2**30:.2f} GiB -> {out}")
    for src, size in files:
        print(f"[{src}] {size / 2**20:.1f} MB", flush=True)
        download(repo, src, out / Path(src).name, size)
    print(f"ALL DONE -> {out}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
