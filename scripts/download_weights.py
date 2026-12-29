"""Скачивание весов моделей в weights/.

Запуск:
  python scripts/download_weights.py                  # smart-turn v3.2 (cpu + gpu)
  python scripts/download_weights.py gigaam-rnnt      # GigaAM v3 RNNT (+ tokenizer)
  python scripts/download_weights.py gigaam-ctc       # GigaAM v3 CTC  (+ tokenizer)
  python scripts/download_weights.py rubert-tiny2     # текстовая модель эксперимента
  python scripts/download_weights.py rubert-base      # диагностика: модель крупнее
  python scripts/download_weights.py --repo <hf-repo> --rev <rev> --file <name> --out <dir>
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import download, hf_list  # noqa: E402

from semantic_vad.paths import GIGAAM_WEIGHTS_DIR, SMART_TURN_WEIGHTS_DIR, WEIGHTS_DIR

GIGAAM_REPO = "ai-sage/GigaAM-v3"
GIGAAM_BACKBONE = ("config.json", "modeling_gigaam.py", "pytorch_model.bin")
GIGAAM_TOKENIZER = ("tokenizer.model",)  # лежит на main, общий для всех ревизий

# имя -> (HF-репозиторий, каталог назначения, [(ревизия, имена файлов)])
MODEL_SETS = {
    "smart-turn": (
        "pipecat-ai/smart-turn-v3",
        SMART_TURN_WEIGHTS_DIR,
        [("main", ("smart-turn-v3.2-cpu.onnx", "smart-turn-v3.2-gpu.onnx"))],
    ),
    "gigaam-ctc": (
        GIGAAM_REPO,
        GIGAAM_WEIGHTS_DIR / "ctc",
        [("ctc", GIGAAM_BACKBONE), ("main", GIGAAM_TOKENIZER)],
    ),
    "rubert-tiny2": (
        "cointegrated/rubert-tiny2",  # MIT; ревизия закреплена
        WEIGHTS_DIR / "rubert-tiny2",
        [
            (
                "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
                (
                    "config.json",
                    "model.safetensors",
                    "special_tokens_map.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "vocab.txt",
                ),
            )
        ],
    ),
    "rubert-base": (
        "DeepPavlov/rubert-base-cased",  # Apache 2.0 (документация DeepPavlov)
        WEIGHTS_DIR / "rubert-base",
        [
            (
                "4036cab694767a299f2b9e6492909664d9414229",
                (
                    "config.json",
                    "pytorch_model.bin",
                    "special_tokens_map.json",
                    "tokenizer_config.json",
                    "vocab.txt",
                ),
            )
        ],
    ),
    "ruelectra-large": (
        "ai-forever/ruElectra-large",  # MIT
        WEIGHTS_DIR / "ruelectra-large",
        [
            (
                "558aeaa464d28e9399a93fa5e806cda0d11c372b",
                (
                    "config.json",
                    "pytorch_model.bin",
                    "special_tokens_map.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "vocab.txt",
                ),
            )
        ],
    ),
    "qwen3-1.7b": (
        "Qwen/Qwen3-1.7B",  # Apache 2.0
        WEIGHTS_DIR / "qwen3-1.7b",
        [
            (
                "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                (
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "vocab.json",
                    "merges.txt",
                    "model.safetensors.index.json",
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                ),
            )
        ],
    ),
    "qwen3-4b": (
        "Qwen/Qwen3-4B",  # Apache 2.0
        WEIGHTS_DIR / "qwen3-4b",
        [
            (
                "1cfa9a7208912126459214e8b04321603b3df60c",
                (
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "vocab.json",
                    "merges.txt",
                    "model.safetensors.index.json",
                    "model-00001-of-00003.safetensors",
                    "model-00002-of-00003.safetensors",
                    "model-00003-of-00003.safetensors",
                ),
            )
        ],
    ),
    "gigaam-rnnt": (
        GIGAAM_REPO,
        GIGAAM_WEIGHTS_DIR / "rnnt",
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
        listing
        if keep_all
        else [
            (p, s) for p, s in listing if p in wanted
        ]  # по пути: имена в подкаталогах повторяются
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
        help="вместе с --repo: качать только эти файлы, путь от корня репозитория (можно повторно)",
    )
    ap.add_argument("--out", default=None, help="вместе с --repo: каталог назначения")
    args = ap.parse_args()

    if args.repo:
        download_rev(
            args.repo,
            args.rev,
            Path(args.out or WEIGHTS_DIR / "custom"),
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
