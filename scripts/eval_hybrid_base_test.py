"""Гибрид «аудио + rubert-base (CTC)» на тесте: один расчёт с настройками эксперимента 1.

Запуск:
    uv run python scripts/eval_hybrid_base_test.py train --seed 42   # и 1, 2
    uv run python scripts/eval_hybrid_base_test.py eval
Веса слияния подбираются на val и без изменений применяются к test.
Выход: data/eval_results/hybrid_base_test.json.
"""

import argparse
import json

import numpy as np
import torch
from eval_hybrid import AUDIO_FILES, SEEDS, describe, mean_delta_ci
from nlp_diagnostics import MODELS, load_split, load_texts

from semantic_vad import data
from semantic_vad.fusion import apply_fusion, fit_fusion
from semantic_vad.paths import EVAL_RESULTS_DIR, SMART_TURN_TEST_RUS_DIR, WEIGHTS_DIR
from semantic_vad.text_classifier import predict_rubert, train_rubert


def test_texts() -> dict[str, str]:
    path = SMART_TURN_TEST_RUS_DIR / "transcripts_gigaam.jsonl"
    records = map(json.loads, path.read_text("utf-8").splitlines())
    return {r["id"]: r["text"] for r in records}


def probs_file(seed: int):
    return EVAL_RESULTS_DIR / f"text_base_test_s{seed}.json"


def train(seed: int) -> None:
    splits, labels = load_split()
    texts, held = load_texts("ctc"), test_texts()
    if set(held) & set(labels):
        raise ValueError("пересечение id между train/val и test")
    directory, lr = MODELS["base"]
    ids = {"val": splits["val_ids"], "test": sorted(held)}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model, info = train_rubert(
        [texts[i] for i in splits["train_ids"]],
        np.array([labels[i] for i in splits["train_ids"]]),
        [texts[i] for i in ids["val"]],
        np.array([labels[i] for i in ids["val"]]),
        seed,
        device,
        lr=lr,
        path=WEIGHTS_DIR / directory,
    )
    out = dict(info)
    for split, source in (("val", texts), ("test", held)):
        probs = predict_rubert(tok, model, [source[i] for i in ids[split]], device)
        out[f"probs_{split}"] = dict(zip(ids[split], map(float, probs)))
    probs_file(seed).write_text(json.dumps(out, ensure_ascii=False))
    weights = WEIGHTS_DIR / f"rubert_base_eot_s{seed}"
    model.save_pretrained(weights)
    tok.save_pretrained(weights)
    print("сохранено:", probs_file(seed))


def evaluate(source=probs_file, report_name: str = "hybrid_base_test") -> None:
    """source(seed) — файл с probs_val и probs_test текстовой модели."""
    splits, labels = load_split()
    test_rows = data.load_rus_split(SMART_TURN_TEST_RUS_DIR)
    ids = {"val": splits["val_ids"], "test": [r.id for r in test_rows]}
    y = {
        "val": np.array([labels[i] for i in ids["val"]]),
        "test": np.array([r.label for r in test_rows]),
    }
    audio, text, weights, hybrid = [], [], {}, []
    for seed in SEEDS:
        a = json.loads((EVAL_RESULTS_DIR / AUDIO_FILES[seed]).read_text())
        t = json.loads(source(seed).read_text())
        pa, pt = (
            {s: np.array([src[f"probs_{s}"][i] for i in ids[s]]) for s in ids}
            for src in (a, t)
        )
        weights[seed] = fit_fusion(pa["val"], pt["val"], y["val"])
        hybrid.append(apply_fusion(weights[seed], pa["test"], pt["test"]))
        audio.append(pa["test"])
        text.append(pt["test"])
    ensemble = np.mean(audio, axis=0)

    report = {
        "split": "test",
        "n": len(test_rows),
        "fusion_weights": weights,
        "models": {
            name: [describe(p, y["test"]) for p in probs]
            for name, probs in (
                ("audio", audio),
                ("text", text),
                ("hybrid", hybrid),
            )
        }
        | {"audio_ensemble": [describe(ensemble, y["test"])]},
        "hybrid_minus_audio": mean_delta_ci(hybrid, audio, y["test"]),
        "hybrid_minus_ensemble": mean_delta_ci(
            hybrid, [ensemble] * len(SEEDS), y["test"]
        ),
    }
    path = EVAL_RESULTS_DIR / f"{report_name}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False))
    print("сохранено:", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("train").add_argument(
        "--seed", type=int, choices=SEEDS, required=True
    )
    sub.add_parser("eval")
    args = ap.parse_args()
    if args.command == "train":
        train(args.seed)
    else:
        evaluate()


if __name__ == "__main__":
    main()
