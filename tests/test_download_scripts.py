"""URL-схемы загрузчика: датаcет-репозитории по умолчанию, модели — отдельный эндпоинт.

HF разводит репозитории по префиксам /api/datasets/... и /api/models/...
(и аналогично /datasets/.../resolve vs /models/.../resolve). Для модельного
репозитория datasets-эндпоинт отвечает 401, поэтому скачивание весов требует
явного указания типа репозитория.
"""

import sys
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import download_data as dd  # noqa: E402
import download_weights as dw  # noqa: E402


def test_resolve_set_gigaam_rnnt_pulls_backbone_from_rnnt_rev_and_tokenizer_from_main():
    repo, out, parts = dw.resolve_set("gigaam-rnnt")
    assert repo == "ai-sage/GigaAM-v3"
    assert out.name == "rnnt" and out.parent.name == "gigaam"
    assert parts == [
        ("rnnt", ("config.json", "modeling_gigaam.py", "pytorch_model.bin")),
        ("main", ("tokenizer.model",)),
    ]


def test_resolve_set_gigaam_ctc_layout_matches_existing_download():
    repo, out, parts = dw.resolve_set("gigaam-ctc")
    assert repo == "ai-sage/GigaAM-v3"
    assert out.name == "ctc" and out.parent.name == "gigaam"
    assert parts[0][0] == "ctc" and "pytorch_model.bin" in parts[0][1]


def test_resolve_set_smart_turn_keeps_v32_files_from_main():
    repo, out, parts = dw.resolve_set("smart-turn")
    assert repo == "pipecat-ai/smart-turn-v3"
    assert out.name == "smart_turn"
    assert parts == [("main", ("smart-turn-v3.2-cpu.onnx", "smart-turn-v3.2-gpu.onnx"))]


def test_resolve_set_unknown_name_raises():
    with pytest.raises(ValueError):
        dw.resolve_set("whisper")


class FakeResponse:
    def __init__(self, payload: bytes = b""):
        self._payload = payload

    def read(self, size: int = -1) -> bytes:
        payload, self._payload = self._payload, b""
        return payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def captured_urls(monkeypatch):
    urls: list[str] = []

    def fake_urlopen(req, timeout=None):
        urls.append(req.full_url)
        return FakeResponse(b"[]")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return urls


def test_hf_list_uses_datasets_endpoint_by_default(captured_urls):
    dd.hf_list("pipecat-ai/smart-turn-data-v3.2-test")
    assert captured_urls == [
        "https://huggingface.co/api/datasets/pipecat-ai/smart-turn-data-v3.2-test"
        "/tree/main?recursive=true"
    ]


def test_hf_list_uses_models_endpoint_for_model_repos(captured_urls):
    dd.hf_list("pipecat-ai/smart-turn-v3", kind="models")
    assert captured_urls == [
        "https://huggingface.co/api/models/pipecat-ai/smart-turn-v3"
        "/tree/main?recursive=true"
    ]


def test_download_resolves_model_files_via_unprefixed_endpoint(captured_urls, tmp_path):
    # 2026-11-05: для pipecat-ai/smart-turn-v3 маршрут /models/.../resolve отвечает 404,
    # working route — без префикса типа репозитория (HF сам определяет тип)
    dst = tmp_path / "smart-turn-v3.2-cpu.onnx"
    with pytest.raises(
        OSError
    ):  # пустой ответ != ожидаемый размер — проверка целостности
        dd.download(
            "pipecat-ai/smart-turn-v3",
            "smart-turn-v3.2-cpu.onnx",
            dst,
            expected=10,
            kind="models",
        )
    assert captured_urls == [
        "https://huggingface.co/pipecat-ai/smart-turn-v3"
        "/resolve/main/smart-turn-v3.2-cpu.onnx"
    ]


def test_download_resolves_dataset_files_via_datasets_endpoint(captured_urls, tmp_path):
    dst = tmp_path / "part.parquet"
    with pytest.raises(OSError):
        dd.download(
            "pipecat-ai/smart-turn-data-v3.2-test",
            "data/part.parquet",
            dst,
            expected=10,
        )
    assert captured_urls == [
        "https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test"
        "/resolve/main/data/part.parquet"
    ]


def test_hf_list_can_target_a_revision(captured_urls):
    dd.hf_list("ai-sage/GigaAM-v3", kind="models", rev="ctc")
    assert captured_urls == [
        "https://huggingface.co/api/models/ai-sage/GigaAM-v3/tree/ctc?recursive=true"
    ]


def test_download_resolves_named_revision(captured_urls, tmp_path):
    dst = tmp_path / "pytorch_model.bin"
    with pytest.raises(OSError):
        dd.download(
            "ai-sage/GigaAM-v3",
            "pytorch_model.bin",
            dst,
            expected=10,
            kind="models",
            rev="ctc",
        )
    assert captured_urls == [
        "https://huggingface.co/ai-sage/GigaAM-v3/resolve/ctc/pytorch_model.bin"
    ]
