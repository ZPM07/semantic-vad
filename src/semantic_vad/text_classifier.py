"""Текстовые классификаторы конца реплики: TF-IDF + логрегрессия и rubert-tiny2."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline, make_union

from semantic_vad.paths import WEIGHTS_DIR

RUBERT_DIR = WEIGHTS_DIR / "rubert-tiny2"
MAX_TOKENS = 128


def last_words(text: str, n: int | None) -> str:
    """Последние n слов расшифровки; n=None — весь текст."""
    if n is None:
        return text
    return " ".join(text.split()[-n:]) if n > 0 else ""


def build_tfidf():
    """Слова 1–2 и символьные 2–5-граммы → логистическая регрессия."""
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"(?u)\b\w+\b"),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2),
    )
    return make_pipeline(features, LogisticRegression(max_iter=2000))


def load_rubert(path: Path = RUBERT_DIR):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # обрезка слева: для конца реплики важнее окончание фразы
    tokenizer = AutoTokenizer.from_pretrained(path, truncation_side="left")
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1)
    return tokenizer, model


def load_lm_lora(path: Path):
    """Языковая модель с головой классификации по последнему токену и LoRA."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        path, truncation_side="left", padding_side="right"
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=1, dtype=torch.bfloat16
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    # голова в float32: шаги оптимизатора меньше точности bfloat16
    model.score.float()
    model.score.register_forward_pre_hook(lambda _, args: (args[0].float(),))
    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules="all-linear",
    )
    model = get_peft_model(model, config)
    # без пересчёта активаций батч 32×128 не помещается в 16 ГБ
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    return tokenizer, model


def _encode(tokenizer, texts: list[str], device: str):
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_TOKENS,
        return_tensors="pt",
    ).to(device)


@torch.no_grad()
def predict_rubert(
    tokenizer, model, texts: list[str], device: str, batch: int = 256
) -> np.ndarray:
    model.eval()
    probs = []
    for i in range(0, len(texts), batch):
        logits = model(**_encode(tokenizer, texts[i : i + batch], device)).logits
        probs.append(logits.reshape(-1).float().sigmoid().cpu())
    return torch.cat(probs).numpy()


def train_rubert(
    train_texts: list[str],
    y_train: np.ndarray,
    val_texts: list[str],
    y_val: np.ndarray,
    seed: int,
    device: str,
    epochs: int = 10,
    batch: int = 32,
    lr: float = 5e-5,
    patience: int = 3,
    path: Path = RUBERT_DIR,
    loader=load_rubert,
):
    """Дообучение RuBERT из каталога path; эпоха выбирается по ROC AUC на val."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tokenizer, model = loader(path)
    model.to(device)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in trainable]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    steps = epochs * (len(train_texts) // batch)
    warmup = max(steps // 10, 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min((s + 1) / warmup, max(steps - s, 0) / max(steps - warmup, 1)),
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    target = torch.tensor(y_train, dtype=torch.float32)
    best_auc, best_state, best_epoch, bad = -1.0, None, -1, 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_texts)).tolist()
        for i in range(0, len(order) - batch + 1, batch):
            idx = order[i : i + batch]
            enc = _encode(tokenizer, [train_texts[j] for j in idx], device)
            loss = loss_fn(
                model(**enc).logits.reshape(-1).float(), target[idx].to(device)
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
        probs = predict_rubert(tokenizer, model, val_texts, device, batch=64)
        auc = roc_auc_score(y_val, probs)
        print(f"  эпоха {epoch}: val AUC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc, best_epoch, bad = auc, epoch, 0
            # только обучаемые веса и на CPU: копия всей LLM не помещается в GPU
            best_state = {n: p.detach().cpu().clone() for n, p in trainable}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state, strict=False)
    return tokenizer, model, {"best_val_auc": float(best_auc), "epoch": best_epoch}
