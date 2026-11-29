"""Скачивание весов моделей в weights/.

Запуск:
  python scripts/download_weights.py                  # smart-turn v3.2 (cpu + gpu)
  python scripts/download_weights.py gigaam-rnnt      # GigaAM v3 RNNT (+ tokenizer)
  python scripts/download_weights.py gigaam-ctc       # GigaAM v3 CTC  (+ tokenizer)
  python scripts/download_weights.py --repo <hf-repo> --rev <rev> --file <name> --out <dir>
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import download, hf_list  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GIGAAM_REPO = "ai-sage/GigaAM-v3"
GIGAAM_BACKBONE = ("config.json", "modeling_gigaam.py", "pytorch_model.bin")
GIGAAM_TOKENIZER = ("tokenizer.model",)  # лежит на main, общий для всех ревизий

# имя -> (HF-репозиторий, каталог назначения, [(ревизия, имена файлов)])
MODEL_SETS = {
    "smart-turn": (
        "pipecat-ai/smart-turn-v3",
        PROJECT_ROOT / "weights" / "smart_turn",
        [("main", ("smart-turn-v3.2-cpu.onnx", "smart-turn-v3.2-gpu.onnx"))],
    ),
    "gigaam-ctc": (
        GIGAAM_REPO,
        PROJECT_ROOT / "weights" / "gigaam" / "ctc",
        [("ctc", GIGAAM_BACKBONE), ("main", GIGAAM_TOKENIZER)],
    ),
    "gigaam-rnnt": (
        GIGAAM_REPO,
        PROJECT_ROOT / "weights" / "gigaam" / "rnnt",
        [("rnnt", GIGAAM_BACKBONE), ("main", GIGAAM_TOKENIZER)],
    ),
}


def resolve_set(name: str):
    try:
        return MODEL_SETS[name]
    except KeyError:
        raise ValueError(
            f"неизвестный набор весов {name!r}; известны: {', '.join(MODEL_SETS)}"
        ) from None


def download_rev(repo: str, rev: str, out: Path, wanted, keep_all: bool) -> None:
    listing = [
        (x["path"], x["size"])
        for x in hf_list(repo, kind="models", rev=rev)
        if x["type"] == "file"
    ]
    files = (
        listing if keep_all else [(p, s) for p, s in listing if Path(p).name in wanted]
    )
    print(
        f"{repo}@{rev}: {len(files)} файлов, {sum(s for _, s in files) / 2**20:.1f} МБ -> {out}"
    )
    for src, size in files:
        print(f"[{src}] {size / 2**20:.1f} МБ", flush=True)
        download(repo, src, out / Path(src).name, size, kind="models", rev=rev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="smart-turn", choices=sorted(MODEL_SETS))
    ap.add_argument(
        "--all",
        action="store_true",
        help="качать все файлы ревизии, а не только перечисленные",
    )
    ap.add_argument(
        "--repo",
        default=None,
        help="произвольный HF-репозиторий моделей (перекрывает именованный набор)",
    )
    ap.add_argument("--rev", default="main")
    ap.add_argument(
        "--file",
        action="append",
        default=None,
        metavar="NAME",
        help="вместе с --repo: качать только эти имена файлов (можно повторно)",
    )
    ap.add_argument("--out", default=None, help="вместе с --repo: каталог назначения")
    args = ap.parse_args()

    if args.repo:
        download_rev(
            args.repo,
            args.rev,
            Path(args.out or PROJECT_ROOT / "weights" / "custom"),
            args.file,
            keep_all=args.all or args.file is None,
        )
    else:
        repo, out, parts = resolve_set(args.name)
        for rev, wanted in parts:
            download_rev(repo, rev, out, wanted, keep_all=args.all)
    print("ГОТОВО")
    return 0


if __name__ == "__main__":
    sys.exit(main())
