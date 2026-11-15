#!/usr/bin/env python3
"""Готовит rus-подвыборку Smart Turn v3.2 train к формату манифеста кита.

Читает part-*.parquet из data/smart_turn_v3.2_train_rus, раскладывает аудио в
wavs/{id}.wav (моно 16 кГц) и пишет manifest.jsonl: label из endpoint_bool
(complete/incomplete), target пустой (у chirp3_1 нет spoken_text, CTC-ветка на
этих данных не используется), split по crc32(id)%10==9 — внутренний val,
тестовый срез бенчмарка не затрагивается.

Запуск: uv run python scripts/smart_turn_prepare.py
"""

import argparse
import json
import zlib
from pathlib import Path

import soundfile as sf

from semantic_vad import data
from semantic_vad.paths import SMART_TURN_TRAIN_RUS_DIR


def split_of(seg_id: str) -> str:
    """Детерминированный внутренний val ~10% обучающей части бенчмарка."""
    return "val" if zlib.crc32(seg_id.encode()) % 10 == 9 else "train"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=SMART_TURN_TRAIN_RUS_DIR)
    parser.add_argument(
        "--out",
        type=Path,
        default=SMART_TURN_TRAIN_RUS_DIR.parent / "smart_turn_rus_train",
    )
    args = parser.parse_args()

    rows = data.load_rus_split(args.src)
    (args.out / "wavs").mkdir(parents=True, exist_ok=True)

    manifest = []
    for i, row in enumerate(rows, 1):
        wav = data.decode_wav(row.audio)
        rel = f"wavs/{row.id}.wav"
        sf.write(args.out / rel, wav, 16000, subtype="PCM_16")
        manifest.append(
            {
                "seg_id": row.id,
                "wav": rel,
                "label": "complete" if row.label else "incomplete",
                "target": "",
                "split": split_of(row.id),
                "midfiller": row.midfiller,
                "endfiller": row.endfiller,
            }
        )
        if i % 2000 == 0:
            print(f"обработано {i}/{len(rows)}", flush=True)

    out_manifest = args.out / "manifest.jsonl"
    with out_manifest.open("w", encoding="utf-8") as f:
        for r in manifest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_val = sum(1 for r in manifest if r["split"] == "val")
    n_comp = sum(1 for r in manifest if r["label"] == "complete")
    print(
        f"строк {len(manifest)} (train {len(manifest) - n_val} / val {n_val}), "
        f"complete {n_comp}; сохранено: {out_manifest}"
    )


if __name__ == "__main__":
    main()
