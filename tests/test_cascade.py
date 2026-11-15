"""Тесты текстового каскада: сообщение без будущего и оценка complete."""

import pytest


from semantic_vad.cascade import complete_score, deploy_user_message


def make_row(**overrides):
    row = {
        "seg_id": "s1",
        "context": ["[operator, 2.0 с] Назовите номер договора"],
        "target": "[client, 1.0 с] у меня вот номер",
        "pause_before": 0.4,
        "after": ["[client, 1.0 с] ещё не закончился"],
        "gap_after": 0.2,
    }
    row.update(overrides)
    return row


class TestDeployUserMessage:
    def test_contains_context_and_target(self):
        msg = deploy_user_message(make_row())
        assert "Назовите номер договора" in msg
        assert "у меня вот номер" in msg
        assert "пауза до целевой реплики: 0.4 с" in msg

    def test_no_future_information(self):
        msg = deploy_user_message(make_row())
        assert "ещё не закончился" not in msg
        assert "ПОСЛЕ" not in msg
        assert "тишина" not in msg

    def test_first_turn_without_context_or_pause(self):
        msg = deploy_user_message(make_row(context=None, pause_before=None))
        assert "ДИАЛОГ ДО" not in msg
        assert "пауза до" not in msg
        assert "ЦЕЛЕВАЯ" in msg


class TestCompleteScore:
    def test_complete_uses_confidence_directly(self):
        assert complete_score("complete", 0.9) == 0.9

    def test_other_classes_invert_confidence(self):
        assert complete_score("incomplete", 0.9) == pytest.approx(0.1)

    def test_missing_confidence_neutral(self):
        assert complete_score("backchannel", None) == 0.5
