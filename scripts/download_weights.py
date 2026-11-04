"""Download Smart Turn v3 ONNX weights into weights/smart_turn/.

Usage:
  python scripts/download_weights.py                  # v3.2 cpu + gpu
  python scripts/download_weights.py --all            # all versions (v3.0, v3.1)
  python scripts/download_weights.py --repo <hf-repo> # any other HF model repo
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import download, hf_list  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "pipecat-ai/smart-turn-v3"
DEFAULT_FILES = {"smart-turn-v3.2-cpu.onnx", "smart-turn-v3.2-gpu.onnx"}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--all", action="store_true",
                    help="download every file in the repo, not just v3.2")
    ap.add_argument("--out", default=PROJECT_ROOT / "weights" / "smart_turn")
    args = ap.parse_args()
    out = Path(args.out)
    listing = [(x["path"], x["size"]) for x in hf_list(args.repo)
               if x["type"] == "file"]
    files = listing if args.all else [
        (p, s) for p, s in listing if Path(p).name in DEFAULT_FILES]
    print(f"{args.repo}: {len(files)} files, {sum(s for _, s in files) / 2**20:.1f} MB")
    for src, size in files:
        print(f"[{src}] {size / 2**20:.1f} MB", flush=True)
        download(args.repo, src, out / Path(src).name, size)
    print(f"ALL DONE -> {out}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
