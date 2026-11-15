"""Чистые функции подготовки аудиторской выборки меток end-of-turn: без ввода-вывода."""

from __future__ import annotations

import random

AUDIT_CSV_COLUMNS: tuple[str, ...] = (
    "seg_id",
    "wav",
    "source",
    "label_llm",
    "confidence",
    "human_label",
)


def stratified_audit_sample(rows: list[dict], per_class: int, seed: int) -> list[dict]:
    """Детерминированная stratified-выборка: не больше per_class строк на класс label.

    При одном seed результат не зависит от порядка строк во входном списке;
    малочисленный класс (< per_class) берётся целиком. Строки возвращаются
    в порядке возрастания seg_id.
    """
    if per_class <= 0:
        raise ValueError(f"per_class должен быть положительным, получено {per_class}")
    by_class: dict[str, list[dict]] = {}
    for row in rows:
        by_class.setdefault(row["label"], []).append(row)
    rng = random.Random(seed)
    picked: list[dict] = []
    for label in sorted(by_class):
        candidates = sorted(by_class[label], key=lambda r: r["seg_id"])
        picked.extend(rng.sample(candidates, min(per_class, len(candidates))))
    return sorted(picked, key=lambda r: r["seg_id"])


def audit_csv_rows(rows: list[dict]) -> list[dict]:
    """Строки csv разметки по колонкам AUDIT_CSV_COLUMNS: human_label пуст у всех."""
    return [
        {
            "seg_id": row["seg_id"],
            "wav": row["wav"],
            "source": row.get("source", ""),
            "label_llm": row["label"],
            "confidence": row.get("confidence", ""),
            "human_label": "",
        }
        for row in rows
    ]
