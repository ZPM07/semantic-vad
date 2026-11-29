"""Выделить подвыборку одного языка из бенчмарка Smart Turn в data/.

Запуск: python scripts/extract_lang.py rus [--split test] [--src <dir>]
Пишет data/smart_turn_v3.2_{split}_{lang}/{lang}.parquet (схема та же).
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import pyarrow.dataset as pads
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", help="ISO-код языка, напр. rus")
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument(
        "--src",
        default=None,
        help="каталог-источник (по умолчанию data/smart_turn_v3.2_<split>)",
    )
    args = ap.parse_args()

    src = (
        Path(args.src)
        if args.src
        else PROJECT_ROOT / "data" / f"smart_turn_v3.2_{args.split}"
    )
    out_dir = PROJECT_ROOT / "data" / f"smart_turn_v3.2_{args.split}_{args.lang}"
    files = sorted(src.glob("*.parquet"))
    if not files:
        print(
            f"в {src} нет parquet — сначала запустите scripts/download_data.py {args.split}"
        )
        return 1

    ds = pads.dataset(src, format="parquet")
    table = ds.to_table(filter=pads.field("language") == args.lang)
    out = out_dir / f"{args.lang}.parquet"
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    n = table.num_rows
    print(f"{args.lang}: {n} строк -> {out}")
    for col in ("endpoint_bool", "synthetic", "midfiller", "endfiller"):
        c = table.column(col).to_pylist()
        print(f"  {col}: " + str({v: c.count(v) for v in sorted(set(c), key=str)}))
    c = table.column("dataset").to_pylist()
    print("  dataset:", dict(Counter(c).most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
