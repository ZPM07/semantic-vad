"""Классификатор конца реплики поверх энкодера GigaAM v3 CTC."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch import Tensor, nn

from semantic_vad.paths import GIGAAM_WEIGHTS_DIR

D_MODEL = 768
LORA_TARGETS = ["linear_q", "linear_k", "linear_v", "linear_out", "linear1", "linear2"]
MLP_HIDDEN = 256
MLP_DROPOUT = 0.2
POOLING_MODES = ("mean_max", "mean", "max", "attention")


def _module(parent: nn.Module, name: str) -> nn.Module:
    """Типизированный доступ к подобъекту: mypy видит атрибуты nn.Module как Tensor | Module."""
    child = getattr(parent, name)
    if not isinstance(child, nn.Module):
        raise TypeError(f"атрибут {name} не является модулем")
    return child


def _masked_subsampling(
    sub: nn.Module, x: Tensor, lengths: Tensor
) -> tuple[Tensor, Tensor]:
    """StridingSubsampling (conv1d-вариант) с занулением паддинга после каждого conv.

    Без маски последний кадр «видит» за границей записи не нули (как при одиночном
    прогоне), а conv-смещение с нулевых фич, что ломает инвариантность к батч-паддингу.
    """
    convs = [m for m in _module(sub, "conv").children() if isinstance(m, nn.Conv1d)]
    if not convs or hasattr(sub, "out"):
        raise ValueError("ожидался conv1d-вариант StridingSubsampling")
    y = x.transpose(1, 2)
    lens = lengths
    for conv in convs:
        y = torch.relu(conv(y))
        # в стабах torch padding может быть и str (наследие 'SAME'); здесь всегда int-кортеж
        pad, k, s = int(conv.padding[0]), int(conv.kernel_size[0]), int(conv.stride[0])
        lens = (lens + 2 * pad - k) // s + 1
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
        json.loads((dirpath / "config.json").read_text())["cfg"]["model"]
    )
    model = instantiate(cfg, _recursive_=False)
    state = torch.load(dirpath / "pytorch_model.bin", map_location="cpu")
    model.load_state_dict(
        {k.removeprefix("model."): v for k, v in state.items()}, strict=True
    )
    pre_encode = model.encoder.pre_encode
    pre_encode.forward = lambda x, lengths: _masked_subsampling(pre_encode, x, lengths)
    return model.to(device).eval()


class EotClassifier(nn.Module):
    """Энкодер GigaAM + маскированный пулинг (по умолчанию mean+max) + голова.

    n_classes<=1 — бинарная голова (Linear 2D→1, логит complete);
    n_classes>1 — голова из плана кита: LN → Linear 2D→256 → ReLU → Dropout 0.2 → Linear 256→C.
    """

    def __init__(
        self,
        backbone: nn.Module,
        freeze_backbone: bool = True,
        dropout: float = 0.1,
        n_classes: int = 1,
        pooling: str = "mean_max",
    ):
        super().__init__()
        self.backbone = backbone
        self.n_classes = n_classes
        if n_classes > 1:
            self.mlp = nn.Sequential(
                nn.LayerNorm(2 * D_MODEL),
                nn.Linear(2 * D_MODEL, MLP_HIDDEN),
                nn.ReLU(),
                nn.Dropout(MLP_DROPOUT),
                nn.Linear(MLP_HIDDEN, n_classes),
            )
        else:
            self.norm = nn.LayerNorm(2 * D_MODEL)
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(2 * D_MODEL, 1)
        self.set_pooling(pooling)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def set_pooling(self, mode: str) -> None:
        """Настроить пулинг до создания оптимизатора или при загрузке весов."""
        if mode not in POOLING_MODES:
            raise ValueError(f"неизвестный пулинг: {mode}")
        self.pooling = mode
        self.query = None
        if mode == "attention":
            # Нулевой запрос начинает с равных весов и сохраняет RNG головы и LoRA.
            weight = self.mlp[0].weight if self.n_classes > 1 else self.norm.weight
            self.query = nn.Parameter(weight.new_zeros(D_MODEL))

    def encode(self, wav: Tensor, length: Tensor) -> Tensor:
        """Волна (B, N) 16 кГц → pooled-вектор (B, 2*D_MODEL)."""
        return pool_frames(*encode_frames(self, wav, length), self.pooling, self.query)

    def head_from_frames(self, enc: Tensor, enc_len: Tensor) -> Tensor:
        """Логиты по кадрам энкодера — общий ствол CE и CTC-веток в тренировке."""
        pooled = pool_frames(enc, enc_len, self.pooling, self.query)
        if self.n_classes > 1:
            return self.mlp(pooled)
        return self.head(self.dropout(self.norm(pooled)))

    def forward(self, wav: Tensor, length: Tensor) -> Tensor:
        """Логиты: (B, 1) — complete для бинарной головы; (B, C) — для многоклассовой."""
        return self.head_from_frames(*encode_frames(self, wav, length))


def encode_frames(
    clf: EotClassifier, wav: Tensor, length: Tensor
) -> tuple[Tensor, Tensor]:
    """Волна (B, N) → кадры энкодера (B, T, D_MODEL) и их длины (B,) — для CTC-ветки."""
    feats, feat_len = _module(clf.backbone, "preprocessor")(wav, length)
    frames = torch.arange(feats.shape[-1], device=feats.device)
    feats = feats * (frames < feat_len.unsqueeze(1)).unsqueeze(1)
    enc, enc_len = _module(clf.backbone, "encoder")(feats, feat_len)
    return enc.transpose(1, 2), enc_len


def pool_frames(
    enc: Tensor, enc_len: Tensor, mode: str = "mean_max", query: Tensor | None = None
) -> Tensor:
    """Маскированный пулинг (B,T,D) → (B,2D). Одну статистику дублируем,
    чтобы во всех опытах сохранить размер, инициализацию и нормализацию головы.
    """
    steps = torch.arange(enc.shape[1], device=enc.device) < enc_len.unsqueeze(1)
    if mode == "attention":
        if query is None:
            raise ValueError("для attention нужен обучаемый вектор запроса")
        scores = (enc * query).sum(-1)
        weights = scores.masked_fill(~steps, torch.finfo(scores.dtype).min).softmax(1)
        pooled = (enc * weights.masked_fill(~steps, 0).unsqueeze(-1)).sum(1)
        return pooled.repeat(1, 2)
    if mode not in ("mean", "max", "mean_max"):
        raise ValueError(f"неизвестный пулинг: {mode}")
    mean = (enc * steps.unsqueeze(-1)).sum(1) / enc_len.clamp(min=1).unsqueeze(1)
    if mode == "mean":
        return mean.repeat(1, 2)
    mx = enc.masked_fill(~steps.unsqueeze(-1), -torch.inf).amax(1)
    mx = torch.nan_to_num(mx, neginf=0.0)
    return mx.repeat(1, 2) if mode == "max" else torch.cat([mean, mx], dim=-1)


def ctc_vocab(dirpath: Path | None = None) -> tuple[list[str], int]:
    """Посимвольный словарь чекпойнта GigaAM CTC и id blank (= len(vocab))."""
    dirpath = Path(dirpath) if dirpath else GIGAAM_WEIGHTS_DIR / "ctc"
    cfg = json.loads((dirpath / "config.json").read_text())
    vocabulary = cfg["cfg"]["model"]["cfg"]["decoding"]["vocabulary"]
    return vocabulary, len(vocabulary)


def text_to_ids(text: str, vocab: list[str]) -> list[int]:
    """Текст → id символов CTC: нижний регистр, отсутствующие в словаре символы отбрасываются."""
    index = {ch: i for i, ch in enumerate(vocab)}
    return [index[ch] for ch in text.lower() if ch in index]


def ctc_frames_loss(
    clf: EotClassifier,
    enc: Tensor,
    enc_len: Tensor,
    targets: Tensor,
    target_lengths: Tensor,
) -> Tensor:
    """CTC-вспомогательный лосс по кадрам энкодера (схема кита).

    Среднее per-sample loss / длина транскрипта; пустые транскрипты (target_length=0)
    в усреднение не входят. При полном их количестве скаляр не имеет градиента —
    ветке снаружи надо пропускать шаг.
    """
    _, blank = ctc_vocab()
    ctc_loss = nn.CTCLoss(blank=blank, reduction="none", zero_infinity=True)
    # CTCHead ожидает (B, D, T) и возвращает log-вероятности (B, T, C);
    # torch.ctc_loss требует (T, N, C), считаем в fp32 ради численной устойчивости
    head = _module(clf.backbone, "head")
    log_probs = head(encoder_output=enc.transpose(1, 2)).float().transpose(0, 1)
    nonempty = target_lengths > 0
    if not bool(nonempty.any()):
        return log_probs.sum() * 0.0
    losses = ctc_loss(
        log_probs[:, nonempty],
        targets[nonempty],
        enc_len[nonempty],
        target_lengths[nonempty],
    )
    return (losses / target_lengths[nonempty].clamp(min=1)).mean()


def ctc_aux_loss(
    clf: EotClassifier,
    wav: Tensor,
    length: Tensor,
    targets: Tensor,
    target_lengths: Tensor,
) -> Tensor:
    """ctc_frames_loss через полный прогон волны (B, N) → кадры → CTC."""
    return ctc_frames_loss(
        clf, *encode_frames(clf, wav, length), targets, target_lengths
    )


def setup_lora(
    clf: EotClassifier, r: int = 16, alpha: int = 32, dropout: float = 0.1
) -> None:
    """Инжекция LoRA в attention/FFN-линейки замороженного энкодера."""
    from peft import LoraConfig, inject_adapter_in_model

    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=LORA_TARGETS,
        bias="none",
    )
    inject_adapter_in_model(config, clf.backbone)


def n_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
