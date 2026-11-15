"""Тесты стратифицированной выборки и csv-разметки для аудита меток end-of-turn."""

import random
from collections import Counter

import pytest

from semantic_vad.audit import (
    AUDIT_CSV_COLUMNS,
    audit_csv_rows,
    stratified_audit_sample,
)

LABELS = ("backchannel", "complete", "incomplete", "wait")


def row(seg_id, label, source=None, confidence=0.9):
    r = {
        "seg_id": seg_id,
        "wav": f"vad_segments/{seg_id}.wav",
        "label": label,
        "confidence": confidence,
        "split": "val",
        "target": f"[client, 1.0 с] текст {seg_id}",
        "after": [],
    }
    if source is not None:
        r["source"] = source
    return r


def make_rows(per_label=50):
    return [
        row(f"{label}-{i:04d}", label, source="infobay")
        for label in LABELS
        for i in range(per_label)
    ]


class TestStratifiedSample:
    def test_cap_per_class_and_all_classes_present(self):
        sample = stratified_audit_sample(make_rows(50), per_class=10, seed=42)
        counts = Counter(r["label"] for r in sample)
        assert set(counts) == set(LABELS)
        assert all(c == 10 for c in counts.values())

    def test_result_sorted_by_seg_id(self):
        ids = [r["seg_id"] for r in stratified_audit_sample(make_rows(50), 10, 1)]
        assert ids == sorted(ids)

    def test_same_seed_is_deterministic(self):
        rows = make_rows(50)
        assert stratified_audit_sample(rows, 10, 7) == stratified_audit_sample(
            rows, 10, 7
        )

    def test_independent_of_input_order(self):
        rows = make_rows(50)
        shuffled = rows[:]
        random.Random(0).shuffle(shuffled)
        assert stratified_audit_sample(rows, 10, 7) == stratified_audit_sample(
            shuffled, 10, 7
        )

    def test_different_seeds_give_different_sample(self):
        rows = make_rows(50)
        first = {r["seg_id"] for r in stratified_audit_sample(rows, 10, 1)}
        second = {r["seg_id"] for r in stratified_audit_sample(rows, 10, 2)}
        assert first != second

    def test_small_class_taken_whole(self):
        rows = [row(f"complete-{i:04d}", "complete") for i in range(20)]
        rows += [row("backchannel-rare-1", "backchannel")]
        rows += [row("backchannel-rare-2", "backchannel")]
        sample = stratified_audit_sample(rows, per_class=10, seed=42)
        counts = Counter(r["label"] for r in sample)
        assert counts == {"complete": 10, "backchannel": 2}

    @pytest.mark.parametrize("per_class", [0, -3])
    def test_nonpositive_per_class_raises(self, per_class):
        with pytest.raises(ValueError, match="per_class"):
            stratified_audit_sample(make_rows(2), per_class, 1)


class TestCsvRows:
    def test_columns_are_the_contract(self):
        assert AUDIT_CSV_COLUMNS == (
            "seg_id",
            "wav",
            "source",
            "label_llm",
            "confidence",
            "human_label",
        )

    def test_row_fields_and_blank_human_label(self):
        rows = [row("a1", "complete", source="datahive"), row("a2", "wait")]
        out = audit_csv_rows(rows)
        assert [tuple(d) for d in out] == [AUDIT_CSV_COLUMNS] * 2
        assert [d["human_label"] for d in out] == ["", ""]
        assert out[0]["seg_id"] == "a1"
        assert out[0]["wav"] == "vad_segments/a1.wav"
        assert out[0]["source"] == "datahive"
        assert out[0]["label_llm"] == "complete"
        assert out[0]["confidence"] == 0.9
        assert out[1]["source"] == ""
