"""Аудит rus-подвыборок Smart Turn и фиксация сплитов train/val (seed=42).

Запуск: uv run python scripts/prepare_splits.py
Выход: data/eval_results/data_audit.json, data/eval_results/splits_seed42.json
"""

import json

from semantic_vad import data
from semantic_vad.paths import (
    EVAL_RESULTS_DIR,
    SMART_TURN_TEST_RUS_DIR,
    SMART_TURN_TRAIN_RUS_DIR,
)

SEED = 42
VAL_FRAC = 0.1


def main() -> None:
    train_raw = data.load_rus_split(SMART_TURN_TRAIN_RUS_DIR)
    test = data.load_rus_split(SMART_TURN_TEST_RUS_DIR)
    print(f"train raw: {len(train_raw)}, test: {len(test)}")

    train, leaked = data.dedup_against(train_raw, test)
    print(f"дубликаты аудио train↔test, удалено из train: {len(leaked)}")

    report = data.audit(train, test)
    report["n_train_raw"] = len(train_raw)
    report["n_leaked_removed"] = len(leaked)
    report["leaked_ids"] = [r.id for r in leaked]

    train_split, val_split = data.stratified_split(train, seed=SEED, val_frac=VAL_FRAC)
    balance = {}
    for name, key in (
        ("label", lambda r: r.label),
        ("midfiller", lambda r: r.midfiller),
        ("endfiller", lambda r: r.endfiller),
    ):
        ft = sum(key(r) for r in train_split) / len(train_split)
        fv = sum(key(r) for r in val_split) / len(val_split)
        balance[name] = {"train": ft, "val": fv, "abs_diff_pp": abs(ft - fv) * 100}
    overlap = {r.id for r in train_split} & {r.id for r in val_split}
    if overlap:
        raise ValueError(f"пересечение train/val: {len(overlap)} id")
    report["split"] = {
        "n_train_split": len(train_split),
        "n_val_split": len(val_split),
        "seed": SEED,
        "val_frac": VAL_FRAC,
        "balance": balance,
    }
    for name, b in balance.items():
        print(
            f"{name}: train {b['train']:.4f} val {b['val']:.4f} "
            f"diff {b['abs_diff_pp']:.2f} п.п."
        )

    (EVAL_RESULTS_DIR / "data_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    manifest = {
        "seed": SEED,
        "val_frac": VAL_FRAC,
        "train_ids": [r.id for r in train_split],
        "val_ids": [r.id for r in val_split],
        "leaked_ids": [r.id for r in leaked],
    }
    (EVAL_RESULTS_DIR / "splits_seed42.json").write_text(
        json.dumps(manifest, ensure_ascii=False)
    )
    print(f"val: {len(val_split)}; артефакты в {EVAL_RESULTS_DIR}")
    print("cross_split_audio_leaks:", report["cross_split_audio_leaks"])
    print("test dur:", report["test"]["dur_s"])
    print("train dur:", report["train"]["dur_s"])


if __name__ == "__main__":
    main()
