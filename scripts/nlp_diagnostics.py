"""Диагностика текстовой модели, шаги 1–2: другая расшифровка и модель крупнее.

Только train и val, тест не читается.

Запуск:
    uv run python scripts/nlp_diagnostics.py train --asr rnnt --model tiny2
    uv run python scripts/nlp_diagnostics.py train --asr ctc --model base
    uv run python scripts/nlp_diagnostics.py report
База (CTC + rubert-tiny2) берётся из text_eot_full.json эксперимента 1.
Выход: data/eval_results/diag_<asr>_<model>.json и diag_report.json.
"""

import argparse
import json

import numpy as np
import torch
from eval_hybrid import AUDIO_FILES, SEEDS, describe, mean_delta_ci
from sklearn.model_selection import StratifiedKFold

from semantic_vad import data
from semantic_vad.fusion import apply_fusion, fit_fusion
from semantic_vad.paths import EVAL_RESULTS_DIR, SMART_TURN_TRAIN_RUS_DIR, WEIGHTS_DIR
from semantic_vad.text_classifier import predict_rubert, train_rubert

MODELS = {"tiny2": ("rubert-tiny2", 5e-5), "base": ("rubert-base", 2e-5)}
TRANSCRIPTS = {
    "ctc": "transcripts_gigaam.jsonl",
    "rnnt": "transcripts_gigaam_rnnt.jsonl",
}
MIN_GAIN = 0.02  # «заметный прирост» accuracy из плана


def load_texts(asr: str) -> dict[str, str]:
    path = SMART_TURN_TRAIN_RUS_DIR / TRANSCRIPTS[asr]
    records = map(json.loads, path.read_text("utf-8").splitlines())
    return {r["id"]: r["text"] for r in records}


def load_split() -> tuple[dict, dict[str, int]]:
    splits = json.loads((EVAL_RESULTS_DIR / "splits_seed42.json").read_text())
    labels = {r.id: r.label for r in data.load_rus_split(SMART_TURN_TRAIN_RUS_DIR)}
    return splits, labels


def is_notable(delta: dict) -> bool:
    return delta["point"] >= MIN_GAIN and delta["ci_low"] > 0


def cross_fit_fusion(p_audio: np.ndarray, p_text: np.ndarray, y: np.ndarray):
    """Слияние на val по 5 фолдам: веса для клипа подобраны без него."""
    out = np.zeros(len(y))
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    for fit, held in folds.split(p_audio, y):
        weights = fit_fusion(p_audio[fit], p_text[fit], y[fit])
        out[held] = apply_fusion(weights, p_audio[held], p_text[held])
    return out


def train(asr: str, size: str, seed_only: int | None = None) -> None:
    splits, labels = load_split()
    texts = load_texts(asr)
    directory, lr = MODELS[size]
    train_texts = [texts[i] for i in splits["train_ids"]]
    val_texts = [texts[i] for i in splits["val_ids"]]
    y_train = np.array([labels[i] for i in splits["train_ids"]])
    y_val = np.array([labels[i] for i in splits["val_ids"]])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for seed in SEEDS if seed_only is None else (seed_only,):
        print(f"{asr} {size} s{seed}", flush=True)
        tok, model, info = train_rubert(
            train_texts,
            y_train,
            val_texts,
            y_val,
            seed,
            device,
            lr=lr,
            path=WEIGHTS_DIR / directory,
        )
        probs = predict_rubert(tok, model, val_texts, device)
        out[f"s{seed}"] = info | {
            "probs_val": dict(zip(splits["val_ids"], map(float, probs)))
        }
        del model
    suffix = "json" if seed_only is None else f"s{seed_only}.part"
    path = EVAL_RESULTS_DIR / f"diag_{asr}_{size}.{suffix}"
    path.write_text(json.dumps(out, ensure_ascii=False))
    print("сохранено:", path)


def merge() -> None:
    merged: dict = {}
    for part in sorted(EVAL_RESULTS_DIR.glob("diag_*.part")):
        merged.setdefault(part.name.split(".")[0], {}).update(
            json.loads(part.read_text())
        )
    for name, runs in merged.items():
        if len(runs) != len(SEEDS):
            raise SystemExit(f"{name}: есть только сиды {sorted(runs)}")
        path = EVAL_RESULTS_DIR / f"{name}.json"
        path.write_text(json.dumps(runs, ensure_ascii=False))
        for part in EVAL_RESULTS_DIR.glob(f"{name}.s*.part"):
            part.unlink()
        print("сохранено:", path)


def report() -> None:
    splits, labels = load_split()
    ids = splits["val_ids"]
    y = np.array([labels[i] for i in ids])

    def vectors(runs: list[dict]) -> list[np.ndarray]:
        return [np.array([r["probs_val"][i] for i in ids]) for r in runs]

    base_file = json.loads((EVAL_RESULTS_DIR / "text_eot_full.json").read_text())
    variants = {"ctc_tiny2": vectors([base_file[f"rubert_full_s{s}"] for s in SEEDS])}
    for path in sorted(EVAL_RESULTS_DIR.glob("diag_*_*.json")):
        if path.name != "diag_report.json":
            runs = json.loads(path.read_text())
            variants[path.stem.removeprefix("diag_")] = vectors(
                [runs[f"s{s}"] for s in SEEDS]
            )

    out: dict = {"split": "val", "n": len(ids), "models": {}, "vs_base": {}}
    for name, probs in variants.items():
        per_seed = [describe(p, y) for p in probs]
        out["models"][name] = {
            "per_seed": per_seed,
            "mean": {k: float(np.mean([m[k] for m in per_seed])) for k in per_seed[0]},
        }
        if name != "ctc_tiny2":
            delta = mean_delta_ci(probs, variants["ctc_tiny2"], y)
            out["vs_base"][name] = delta | {"notable": is_notable(delta["accuracy"])}

    audio = [
        json.loads((EVAL_RESULTS_DIR / AUDIO_FILES[s]).read_text())["probs_val"]
        for s in SEEDS
    ]
    audio = [np.array([probs[i] for i in ids]) for probs in audio]
    out["hybrid_minus_audio"] = {
        name: mean_delta_ci(
            [cross_fit_fusion(a, t, y) for a, t in zip(audio, probs, strict=True)],
            audio,
            y,
        )
        for name, probs in variants.items()
    }

    if (SMART_TURN_TRAIN_RUS_DIR / TRANSCRIPTS["rnnt"]).exists():
        ctc, rnnt = load_texts("ctc"), load_texts("rnnt")
        out["transcripts_differ"] = {}
        for split in ("train", "val"):
            pairs = [(ctc[i].split(), rnnt[i].split()) for i in splits[f"{split}_ids"]]
            out["transcripts_differ"][split] = {
                "full": float(np.mean([a != b for a, b in pairs])),
                "last3": float(np.mean([a[-3:] != b[-3:] for a, b in pairs])),
            }

    path = EVAL_RESULTS_DIR / "diag_report.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for name, m in out["models"].items():
        print(f"{name:12s} " + "  ".join(f"{k} {v:.4f}" for k, v in m["mean"].items()))
    for name, delta in out["vs_base"].items():
        print(name, "− ctc_tiny2:", json.dumps(delta))
    for name, delta in out["hybrid_minus_audio"].items():
        print(f"гибрид({name}) − аудио:", json.dumps(delta))
    print("расхождение расшифровок:", out.get("transcripts_differ"))
    print("сохранено:", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--asr", choices=TRANSCRIPTS, required=True)
    tr.add_argument("--model", choices=MODELS, required=True)
    tr.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        help="один сид (для параллельного запуска); пишет *.s<seed>.part",
    )
    sub.add_parser("merge", help="собрать *.s<seed>.part в diag_<asr>_<model>.json")
    sub.add_parser("report")
    args = ap.parse_args()
    if args.command == "train":
        train(args.asr, args.model, args.seed)
    elif args.command == "merge":
        merge()
    else:
        report()


if __name__ == "__main__":
    main()
