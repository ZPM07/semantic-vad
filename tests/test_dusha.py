"""Тесты пайплайна подготовки DUSHa: id, сегментный текст, сниппеты, разметка, манифест."""

import pytest

from semantic_vad import dusha


def seg(start, end, text, seg_id=None, call_id="c1", n_words=None):
    return {
        "seg_id": seg_id or f"{call_id}__client__{int(start * 1000):07d}",
        "set": "train",
        "call_id": call_id,
        "role": "client",
        "wav": f"vad_segments/train/{call_id}/client/seg.wav",
        "start": start,
        "end": end,
        "duration": round(end - start, 3),
        "text": text,
        "n_words": n_words if n_words is not None else len(text.split()),
    }


class TestRecordingId:
    def test_format_stable(self):
        assert dusha.recording_id("train", 3, 42) == "train-s03-r000042"
        assert dusha.recording_id("test", 0, 0) == "test-s00-r000000"

    def test_ids_unique_across_shards(self):
        ids = {dusha.recording_id("train", s, r) for s in range(48) for r in (0, 1)}
        assert len(ids) == 96


class TestSegmentText:
    words = [
        {"word": "Я", "start": 0.0, "end": 0.2},
        {"word": "слушаю", "start": 0.4, "end": 0.9},
        {"word": "вас", "start": 3.0, "end": 3.3},
    ]

    def test_word_included_by_midpoint(self):
        text, n = dusha.segment_text(self.words, 0.0, 0.7)
        assert text == "Я слушаю"
        assert n == 2

    def test_boundary_midpoint(self):
        # середина «слушаю» = 0.65; граница end=0.65 включается (как в ките, <=)
        text, n = dusha.segment_text(self.words, 0.0, 0.65)
        assert text == "Я слушаю" and n == 2

    def test_empty_range(self):
        text, n = dusha.segment_text(self.words, 1.0, 2.9)
        assert text == "" and n == 0


class TestSnippets:
    dialog = [
        seg(0.0, 1.5, "Здравствуйте"),
        seg(2.0, 4.0, "могу уточнить номер"),
        seg(4.2, 6.0, "карты пожалуйста"),
    ]

    def test_build_dialogs_sorts_by_start(self):
        rows = [self.dialog[2], self.dialog[0], self.dialog[1]]
        dialogs = dusha.build_dialogs(rows)
        assert [r["start"] for r in dialogs["c1"]] == [0.0, 2.0, 4.2]

    def test_middle_snippet_fields(self):
        s = dusha.make_snippet(self.dialog, 1)
        assert s["id"] == self.dialog[1]["seg_id"]
        assert s["pause_before"] == 0.5  # 2.0 - 1.5
        assert s["gap_after"] == 0.2  # 4.2 - 4.0
        assert s["next_role"] == "client"
        assert s["context"] == ["[client, 1.5 с] Здравствуйте"]
        assert s["target"] == "[client, 2.0 с] могу уточнить номер"
        assert s["after"] == ["[client, 1.8 с] карты пожалуйста"]
        assert s["target_n_words"] == 3

    def test_first_and_last_snippets(self):
        first = dusha.make_snippet(self.dialog, 0)
        assert first["pause_before"] is None and first["context"] == []
        last = dusha.make_snippet(self.dialog, 2)
        assert last["after"] == [] and last["gap_after"] is None
        assert last["next_role"] is None


class TestUserMessage:
    def test_full_message(self):
        snippet = {
            "context": ["[client, 1.0 с] привет"],
            "pause_before": 0.5,
            "target": "[client, 2.0 с] секунду",
            "after": ["[client, 1.0 с] готово"],
            "gap_after": 1.25,
        }
        msg = dusha.build_user_message(snippet)
        assert "ДИАЛОГ ДО:\n[client, 1.0 с] привет" in msg
        assert "ЦЕЛЕВАЯ РЕПЛИКА (её размечаем): [client, 2.0 с] секунду" in msg
        assert "пауза до целевой реплики: 0.5 с" in msg
        assert "тишина после целевой реплики: 1.25 с" in msg

    def test_negative_gap_is_interruption(self):
        snippet = {"after": ["[client, 0.5 с] да"], "gap_after": -0.3, "target": "x"}
        assert "ПЕРЕБИВАНИЕ" in dusha.build_user_message(snippet)

    def test_no_after_marker(self):
        msg = dusha.build_user_message({"target": "x", "after": []})
        assert "звонок в этой дорожке закончился" in msg
        assert "ДИАЛОГ ДО" not in msg


class TestParseLabelResponse:
    def test_plain_json(self):
        out = dusha.parse_label_response(
            '{"class": "complete", "confidence": 0.9, "reason": "да"}'
        )
        assert out == ("complete", 0.9, "да")

    def test_code_fence(self):
        raw = '```json\n{"class": "wait", "confidence": 0.7, "reason": "просьба подождать"}\n```'
        assert dusha.parse_label_response(raw)[0] == "wait"

    def test_reasoning_text_with_braces_before_json(self):
        raw = 'Рассуждаю: {не тот класс}, думаю {"вложенный": {"внутр": 1}}.\n{"class": "backchannel", "confidence": 0.8, "reason": "угу"}'
        assert dusha.parse_label_response(raw) == ("backchannel", 0.8, "угу")

    def test_trailing_text_after_json(self):
        raw = '{"class": "incomplete", "confidence": 1.0, "reason": "обрыв"} Итого: incomplete'
        assert dusha.parse_label_response(raw)[0] == "incomplete"

    def test_unknown_class_raises(self):
        with pytest.raises(ValueError, match="класс"):
            dusha.parse_label_response('{"class": "partial", "confidence": 0.5}')

    def test_no_json_raises(self):
        with pytest.raises(ValueError, match="JSON"):
            dusha.parse_label_response("мне нужна дополнительная информация")


class TestLabelOneParsing:
    def test_system_prompt_verbatim_markers(self):
        prompt = dusha.SYSTEM_PROMPT
        assert prompt.startswith("# Роль")
        assert '"class": "complete|incomplete|backchannel|wait"' in prompt
        assert "# Правила" in prompt and "# Примеры" in prompt


class TestSplitAndManifest:
    def test_split_from_hf_set(self):
        assert dusha.split_from_set("train") == "train"
        assert dusha.split_from_set("test") == "val"

    def test_manifest_row_merges_snippet_label_segment(self):
        s = dusha.make_snippet(TestSnippets.dialog, 1)
        lab = {"class": "incomplete", "confidence": 0.9, "reason": "продолжение"}
        row = dusha.manifest_row(s, lab, TestSnippets.dialog[1])
        assert row["seg_id"] == s["id"]
        assert row["label"] == "incomplete"
        assert row["start"] == 2.0 and row["end"] == 4.0
        assert row["split"] == "train"
        assert row["set"] == "train"
        assert row["reason"] == "продолжение"

    def test_build_report_counts(self):
        rows = [
            {"label": "complete", "confidence": 0.9, "call_id": "a", "split": "train"},
            {"label": "complete", "confidence": 0.5, "call_id": "b", "split": "train"},
            {"label": "wait", "confidence": 0.8, "call_id": "c", "split": "val"},
        ]
        report = dusha.build_report(rows)
        assert report["total"] == 3
        assert report["classes"] == {"complete": 2, "wait": 1}
        assert report["wait_share"] == pytest.approx(1 / 3)
        assert report["per_split"]["train"]["complete"] == 2
        assert report["per_split"]["val"]["wait"] == 1
        assert report["confidence_lt_070"] == 1
        assert report["recordings"] == 3
