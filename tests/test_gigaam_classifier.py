"""Тесты классификатора EoT поверх GigaAM: размеры головы, инвариантность к паддингу, LoRA."""

import pytest
import torch

pytest.importorskip("torch")

from semantic_vad.gigaam_classifier import (  # noqa: E402
    EotClassifier, load_backbone, n_trainable, setup_lora,
)


@pytest.fixture(scope="module")
def backbone():
    return load_backbone(device="cpu")


def forward_pair(clf, wav_a, wav_b):
    with torch.no_grad():
        solo_a = clf(wav_a.unsqueeze(0), torch.tensor([wav_a.shape[-1]]))
        solo_b = clf(wav_b.unsqueeze(0), torch.tensor([wav_b.shape[-1]]))
    n = max(wav_a.shape[-1], wav_b.shape[-1])
    pad = lambda w: torch.cat([w, torch.zeros(n - w.shape[-1])])
    batch = torch.stack([pad(wav_a), pad(wav_b)])
    lens = torch.tensor([wav_a.shape[-1], wav_b.shape[-1]])
    with torch.no_grad():
        both = clf(batch, lens)
    return solo_a, solo_b, both


def test_trainable_params_head_only(backbone):
    clf = EotClassifier(backbone, freeze_backbone=True)
    assert n_trainable(clf) == 4609  # LayerNorm(1536) + Linear(1536,1)


def test_trainable_params_extra_dim(backbone):
    clf = EotClassifier(backbone, freeze_backbone=True, extra_dim=8)
    assert n_trainable(clf) == 4609 + 8


def test_forward_shape(backbone):
    clf = EotClassifier(backbone, freeze_backbone=True).eval()
    wav = torch.randn(24000)  # 1.5 с
    logits = clf(wav.unsqueeze(0), torch.tensor([24000]))
    assert logits.shape == (1, 1)
    assert torch.isfinite(logits).all()


def test_batch_padding_invariance(backbone):
    clf = EotClassifier(backbone, freeze_backbone=True).eval()
    torch.manual_seed(0)
    wav_a = torch.randn(16000 * 2) * 0.05
    wav_b = torch.randn(16000 * 3) * 0.05
    solo_a, solo_b, both = forward_pair(clf, wav_a, wav_b)
    assert (both[0] - solo_a).abs().max() < 1e-4
    assert (both[1] - solo_b).abs().max() < 1e-4


def test_lora_trainable_count(backbone):
    clf = EotClassifier(backbone, freeze_backbone=True)
    setup_lora(clf, r=16, alpha=32, dropout=0.1)
    n = n_trainable(clf)
    assert 1_000_000 <= n <= 10_000_000
