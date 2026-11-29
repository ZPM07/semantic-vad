"""Zero-shot базлайн Smart Turn v3.2 (ONNX) на val и test rus.

Препроцессинг повторяет эталонный pipecat-ai/smart-turn inference.py:
усечение до последних 8 с (паддинг нулями слева), WhisperFeatureExtractor(chunk_length=8).

Запуск: uv run python scripts/eval_smart_turn.py
Выход: data/eval_results/baseline_smart_turn_v3.2.json (поэкземплярные вероятности + метрики)
"""

import json

import numpy as np
import onnxruntime as ort
from transformers import WhisperFeatureExtractor

from semantic_vad import data, metrics
from semantic_vad.paths import (
    EVAL_RESULTS_DIR,
    SMART_TURN_TEST_RUS_DIR,
    SMART_TURN_TRAIN_RUS_DIR,
    SMART_TURN_WEIGHTS_DIR,
)

WINDOW_SAMPLES = 8 * 16000
BATCH = 16


def to_window(wav: np.ndarray) -> np.ndarray:
    """Как truncate_audio_to_last_n_seconds: >8 с — последние 8 с, <8 с — паддинг нулями слева."""
    if len(wav) > WINDOW_SAMPLES:
        return wav[-WINDOW_SAMPLES:]
    if len(wav) < WINDOW_SAMPLES:
        return np.pad(wav, (WINDOW_SAMPLES - len(wav), 0), mode="constant")
    return wav


def build_session() -> ort.InferenceSession:
    return ort.InferenceSession(
        str(SMART_TURN_WEIGHTS_DIR / "smart-turn-v3.2-cpu.onnx"),
        providers=["CPUExecutionProvider"],
    )


def predict_probs(
    session: ort.InferenceSession,
    extractor: WhisperFeatureExtractor,
    rows: list[data.SnippetRow],
) -> np.ndarray:
    probs = np.zeros(len(rows))
    for start in range(0, len(rows), BATCH):
        chunk = rows[start : start + BATCH]
        windows = [to_window(data.decode_wav(r.audio)) for r in chunk]
        inputs = extractor(
            windows,
            sampling_rate=16000,
            return_tensors="np",
            padding="max_length",
            max_length=WINDOW_SAMPLES,
            truncation=True,
            do_normalize=True,
        )
        out = session.run(None, {"input_features": inputs.input_features})
        probs[start : start + len(chunk)] = np.asarray(out[0]).reshape(len(chunk), -1)[
            :, 0
        ]
    return probs


def summarize(rows, probs: np.ndarray, thr: float) -> dict:
    y = np.array([r.label for r in rows])
    mid = np.array([r.midfiller for r in rows])
    end = np.array([r.endfiller for r in rows])
    return {
        "global": metrics.binary_metrics(probs, y, thr),
        "strata": metrics.strata_metrics(probs, y, mid, end, thr),
    }


def bootstrap_summary(rows, probs: np.ndarray) -> dict:
    y = np.array([r.label for r in rows])
    out = {}
    for name in ("f1_complete", "accuracy", "roc_auc"):
        fn = lambda yy, pp: metrics.binary_metrics(pp, yy)[name]  # noqa: E731
        lo, hi = metrics.bootstrap_ci(y, probs, fn, n_boot=2000, seed=42)
        out[name] = {"ci_low": lo, "ci_high": hi}
    return out


def main() -> None:
    session = build_session()
    extractor = WhisperFeatureExtractor(chunk_length=8)

    manifest = json.loads((EVAL_RESULTS_DIR / "splits_seed42.json").read_text())
    train_rows = data.load_rus_split(SMART_TURN_TRAIN_RUS_DIR)
    val_ids = set(manifest["val_ids"])
    val_rows = [r for r in train_rows if r.id in val_ids]
    test_rows = data.load_rus_split(SMART_TURN_TEST_RUS_DIR)

    print(f"val: {len(val_rows)}, test: {len(test_rows)}")
    probs_val = predict_probs(session, extractor, val_rows)
    probs_test = predict_probs(session, extractor, test_rows)

    thr_val, f1_val = metrics.best_f1_threshold(
        probs_val, np.array([r.label for r in val_rows])
    )
    test_arr = np.array([r.label for r in test_rows])
    thr_test, f1_test_oracle = metrics.best_f1_threshold(probs_test, test_arr)

    result = {
        "model": "smart-turn-v3.2 (ONNX cpu, zero-shot)",
        "preprocessing": "truncate to last 8 s / left zero-pad; WhisperFeatureExtractor(chunk_length=8); sigmoid in-graph",
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "val": {
            "at_0.5": summarize(val_rows, probs_val, 0.5),
            "best_f1": {"threshold": thr_val, "f1": f1_val},
            "at_val_best": summarize(val_rows, probs_val, thr_val),
        },
        "test": {
            "at_0.5": summarize(test_rows, probs_test, 0.5),
            "at_val_best_thr": summarize(test_rows, probs_test, thr_val),
            "bootstrap_95ci": bootstrap_summary(test_rows, probs_test),
            "oracle_best_f1": {"threshold": thr_test, "f1": f1_test_oracle},
        },
        "probs_test": {r.id: float(p) for r, p in zip(test_rows, probs_test)},
        "probs_val": {r.id: float(p) for r, p in zip(val_rows, probs_val)},
    }
    (EVAL_RESULTS_DIR / "baseline_smart_turn_v3.2.json").write_text(
        json.dumps(result, ensure_ascii=False)
    )

    auc = result["test"]["at_0.5"]["global"]["roc_auc"]
    print(json.dumps(result["test"]["at_0.5"], ensure_ascii=False, indent=2))
    print(
        "val best thr:",
        round(thr_val, 3),
        "→ test at val thr:",
        result["test"]["at_val_best_thr"]["global"],
    )
    print(
        "GATE 1 sanity (AUC > 0.65):",
        "PASS" if auc > 0.65 else "FAIL",
        f"AUC={auc:.4f}",
    )


if __name__ == "__main__":
    main()
