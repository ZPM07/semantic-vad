"""Общие фикстуры: backbone GigaAM CTC доступен только со скачанными весами."""

import pytest

from semantic_vad.paths import GIGAAM_WEIGHTS_DIR

NEED_CTC_WEIGHTS = (
    "нужны веса GigaAM CTC: uv run python scripts/download_weights.py gigaam-ctc"
)
CTC_BACKBONE_FILES = ("config.json", "modeling_gigaam.py", "pytorch_model.bin")


def ctc_weights_ready() -> bool:
    ctc_dir = GIGAAM_WEIGHTS_DIR / "ctc"
    return all((ctc_dir / name).exists() for name in CTC_BACKBONE_FILES)


@pytest.fixture(scope="module")
def backbone():
    if not ctc_weights_ready():
        pytest.skip(NEED_CTC_WEIGHTS)
    pytest.importorskip("torch")
    from semantic_vad.gigaam_classifier import load_backbone

    return load_backbone(device="cpu")
