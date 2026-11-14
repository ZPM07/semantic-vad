#!/usr/bin/env python3
"""Финальный датасет end-of-turn из DUSHa: сниппеты + метки + таймкоды + сплит.

Вход (в data/dusha):
- snippets_all.jsonl — сниппеты (dusha_snippets.py);
- labels_all.jsonl   — метки LLM (dusha_label.py);
- vad_segments/segments.jsonl — сегменты ВАД (dusha_cut.py).

Выход:
- manifest.jsonl — строки формата кита (seg_id…split), сплит по HF-split:
  train→train, test→val (пересечения дикторов между ними нет);
- report.json    — сводка классов, уверенность, размеры сплитов.
Запуск: uv run scripts/dusha_manifest.py
"""

import argparse
import json
from pathlib import Path

from semantic_vad.dusha import build_report, manifest_row
from semantic_vad.paths import DUSHA_DIR


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DUSHA_DIR)
    args = ap.parse_args()

    snips = {
        s["id"]: s
        for s in map(
            json.loads, open(args.root / "snippets_all.jsonl", encoding="utf-8")
        )
    }
    labels = {}
    with open(args.root / "labels_all.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec.get("class"):
                    labels[rec["id"]] = rec
    segs = {
        s["seg_id"]: s
        for s in map(
            json.loads,
            open(args.root / "vad_segments" / "segments.jsonl", encoding="utf-8"),
        )
    }

    rows = []
    no_label = 0
    with open(args.root / "manifest.jsonl", "w", encoding="utf-8") as f:
        for sid, s in snips.items():
            lab = labels.get(sid)
            if not lab:
                no_label += 1
                continue
            row = manifest_row(s, lab, segs.get(sid))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)

    report = build_report(rows)
    report["snippets_wo_label"] = no_label
    with open(args.root / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
