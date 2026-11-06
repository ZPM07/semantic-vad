"""Бинарный классификатор конца реплики поверх энкодера GigaAM v3 CTC."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

import torch
from torch import Tensor, nn

from semantic_vad.paths import GIGAAM_WEIGHTS_DIR

D_MODEL = 768
LORA_TARGETS = ["linear_q", "linear_k", "linear_v", "linear_out", "linear1", "linear2"]


def _masked_subsampling(sub: nn.Module, x: Tensor, lengths: Tensor) -> Tuple[Tensor, Tensor]:
    """StridingSubsampling (conv1d-вариант) с занулением паддинга после каждого conv.

    Без маски последний кадр «видит» за границей записи не нули (как при одиночном
    прогоне), а conv-смещение с нулевых фич, что ломает инвариантность к батч-паддингу.
    """
    convs = [m for m in sub.conv if isinstance(m, nn.Conv1d)]
    assert convs and not hasattr(sub, "out"), "ожидается conv1d subsampling"
    y = x.transpose(1, 2)
    lens = lengths
    for conv in convs:
        y = torch.relu(conv(y))
        lens = (lens + 2 * conv.padding[0] - conv.kernel_size[0]) // conv.stride[0] + 1
        keep = torch.arange(y.shape[-1], device=y.device) < lens.unsqueeze(1)
        y = y * keep.unsqueeze(1)
    return y.transpose(1, 2), lens


def load_backbone(dirpath: Path | None = None, device: str = "cpu") -> nn.Module:
    """GigaAMASR (CTC) из локального каталога весов, без сетевых обращений."""
    dirpath = Path(dirpath) if dirpath else GIGAAM_WEIGHTS_DIR / "ctc"
    sys.path.insert(0, str(dirpath))
    import omegaconf
    from hydra.utils import instantiate

    cfg = omegaconf.OmegaConf.create(
        json.loads((dirpath / "config.json").read_text())["cfg"]["model"])
    model = instantiate(cfg, _recursive_=False)
    state = torch.load(dirpath / "pytorch_model.bin", map_location="cpu")
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()},
                          strict=True)
    pre_encode = model.encoder.pre_encode
    pre_encode.forward = lambda x, lengths: _masked_subsampling(pre_encode, x, lengths)
    return model.to(device).eval()


class EotClassifier(nn.Module):
    """Энкодер GigaAM + маскированный mean+max pooling + линейная голова.

    extra_dim > 0 добавляет к pooled-вектору внешние признаки (просодия),
    переданные в forward вторым входом головы.
    """

    def __init__(self, backbone: nn.Module, freeze_backbone: bool = True,
                 dropout: float = 0.1, extra_dim: int = 0):
        super().__init__()
        self.backbone = backbone
        self.extra_dim = extra_dim
        self.norm = nn.LayerNorm(2 * D_MODEL)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * D_MODEL + extra_dim, 1)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def encode(self, wav: Tensor, length: Tensor) -> Tensor:
        """Волна (B, N) 16 кГц → pooled-вектор (B, 2*D_MODEL)."""
        feats, feat_len = self.backbone.preprocessor(wav, length)
        frames = torch.arange(feats.shape[-1], device=feats.device)
        feats = feats * (frames < feat_len.unsqueeze(1)).unsqueeze(1)
        enc, enc_len = self.backbone.encoder(feats, feat_len)
        enc = enc.transpose(1, 2)
        steps = torch.arange(enc.shape[1], device=enc.device) < enc_len.unsqueeze(1)
        mean = (enc * steps.unsqueeze(-1)).sum(1) / enc_len.clamp(min=1).unsqueeze(1)
        mx = enc.masked_fill(~steps.unsqueeze(-1), -torch.inf).amax(1)
        return torch.cat([mean, torch.nan_to_num(mx, neginf=0.0)], dim=-1)

    def head_forward(self, emb: Tensor, extra: Tensor | None = None) -> Tensor:
        """Голова поверх готового pooled-вектора (без энкодера и dropout)."""
        z = self.norm(emb)
        if self.extra_dim:
            if extra is None:
                raise ValueError(f"ожидаются признаки размера {self.extra_dim}")
            z = torch.cat([z, extra.to(z.dtype)], dim=-1)
        return self.head(z)

    def forward(self, wav: Tensor, length: Tensor,
                extra: Tensor | None = None) -> Tensor:
        """Логит вероятности complete, форма (B, 1). extra — (B, extra_dim)."""
        return self.dropout(self.head_forward(self.encode(wav, length), extra))


def setup_lora(clf: EotClassifier, r: int = 16, alpha: int = 32,
               dropout: float = 0.1) -> None:
    """Инжекция LoRA в attention/FFN-линейки замороженного энкодера."""
    from peft import LoraConfig, inject_adapter_in_model

    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                        target_modules=LORA_TARGETS, bias="none")
    inject_adapter_in_model(config, clf.backbone)


def n_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
