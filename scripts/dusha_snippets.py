#!/usr/bin/env python3
"""Сниппеты для LLM-разметки end-of-turn по сегментам DUSHa (формат кита).

DUSHa — одиночные зачитанные реплики: «диалог» записи = её сегменты ВАД в
хронологическом порядке, роль одна — client. Контекст/после строятся как в
build_snippets.py кита, пилотная выборка не нужна (промпт заморожен).

Вход:  vad_segments/segments.jsonl.
Выход: snippets_all.jsonl — все сегменты с n_words >= 1.
Запуск: uv run scripts/dusha_snippets.py
"""

import argparse
import json
from pathlib import Path

from semantic_vad.dusha import build_dialogs, make_snippet
from semantic_vad.paths import DUSHA_DIR


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DUSHA_DIR)
    args = ap.parse_args()

    rows = [
        json.loads(line)
        for line in open(
            args.root / "vad_segments" / "segments.jsonl", encoding="utf-8"
        )
        if line.strip()
    ]
    dialogs = build_dialogs(rows)

    n = 0
    with open(args.root / "snippets_all.jsonl", "w", encoding="utf-8") as f:
        for dialog in dialogs.values():
            for i, r in enumerate(dialog):
                if r["n_words"] < 1:
                    continue
                f.write(json.dumps(make_snippet(dialog, i), ensure_ascii=False) + "\n")
                n += 1
    print(f"сниппетов: {n} из {len(rows)} сегментов")


if __name__ == "__main__":
    main()
