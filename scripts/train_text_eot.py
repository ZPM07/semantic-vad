"""Эксперименты 1 и 3: текстовые модели конца реплики на Smart Turn rus.

Запуск: uv run python scripts/train_text_eot.py {full,last3,last5,last10}
Окна независимы, их можно обучать параллельно. Обучает TF-IDF и rubert-tiny2 (сиды 42, 1, 2) на выбранном окне (весь текст
или последние 3/5/10 слов). Сохраняет вероятности val и test по id в
data/eval_results/text_eot_<окно>.json. Метрики test здесь НЕ считаются — это делает
scripts/eval_hybrid.py --test после фиксации настроек.
"""

import argparse
import json

import numpy as np
import torch

from semantic_vad import data
from semantic_vad.paths import (
    EVAL_RESULTS_DIR,
    SMART_TURN_TEST_RUS_DIR,
    SMART_TURN_TRAIN_RUS_DIR,
    WEIGHTS_DIR,
)
from semantic_vad.text_classifier import (
    build_tfidf,
    last_words,
    predict_rubert,
    train_rubert,
)

SEEDS = (42, 1, 2)
WINDOWS = {"full": None, "last3": 3, "last5": 5, "last10": 10}


def load_texts(directory) -> dict[str, str]:
    path = directory / "transcripts_gigaam.jsonl"
    records = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    return {r["id"]: r["text"] for r in records}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("window", choices=WINDOWS)
    window_name = ap.parse_args().window
    window = WINDOWS[window_name]
    splits = json.loads((EVAL_RESULTS_DIR / "splits_seed42.json").read_text())
    labels = {r.id: r.label for r in data.load_rus_split(SMART_TURN_TRAIN_RUS_DIR)}
    texts = load_texts(SMART_TURN_TRAIN_RUS_DIR)
    test_texts = load_texts(SMART_TURN_TEST_RUS_DIR)
    ids = {
        "train": splits["train_ids"],
        "val": splits["val_ids"],
        "test": sorted(test_texts),
    }
    if set(ids["train"]) & set(ids["val"]) or set(ids["test"]) & set(labels):
        raise ValueError("пересечение id между train/val/test")
    texts.update(test_texts)
    y_train = np.array([labels[i] for i in ids["train"]])
    y_val = np.array([labels[i] for i in ids["val"]])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}

    def store(name, predict, window, info):
        out[name] = dict(info)
        for split in ("val", "test"):
            probs = predict([last_words(texts[i], window) for i in ids[split]])
            out[name][f"probs_{split}"] = dict(zip(ids[split], map(float, probs)))

    train_texts = [last_words(texts[i], window) for i in ids["train"]]
    val_texts = [last_words(texts[i], window) for i in ids["val"]]

    tfidf = build_tfidf().fit(train_texts, y_train)
    store(f"tfidf_{window_name}", lambda t: tfidf.predict_proba(t)[:, 1], window, {})

    for seed in SEEDS:
        name = f"rubert_{window_name}_s{seed}"
        print(name, flush=True)
        tok, model, info = train_rubert(
            train_texts, y_train, val_texts, y_val, seed, device
        )
        store(name, lambda t: predict_rubert(tok, model, t, device), window, info)
        if window is None:
            directory = WEIGHTS_DIR / f"rubert_eot_s{seed}"
            model.save_pretrained(directory)
            tok.save_pretrained(directory)

    path = EVAL_RESULTS_DIR / f"text_eot_{window_name}.json"
    path.write_text(json.dumps(out, ensure_ascii=False))
    print("сохранено:", path)


if __name__ == "__main__":
    main()
