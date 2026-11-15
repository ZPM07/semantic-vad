"""Бинарный EoT complete-vs-rest на нашей разметке: наши модели против Smart Turn v3.2.

Метрики берём те же, что у бенчмарка Smart Turn (P(complete) при пороге 0.5,
ROC/PR AUC, парный бутстреп), чтобы zero-shot базлайн и наши чекпойнты
сравнивались на нашей val-выборке в одинаковых единицах. Для наших моделей
считаем два протокола: полное аудио и окно последних 8 с — родной протокол
Smart Turn, в нём сравнение свобод от различия длины входа.

Запуск:
  uv run python scripts/eval_binary_our_data.py \
      --manifest data/dusha/manifest_10h.jsonl --root data/dusha \
      --checkpoint weights/gigaam_eot_binary_dusha_lora_best/model.pt \
      --out-json data/eval_results/binary_dusha_val.json
Выход: json с поэкземплярными вероятностями, метриками и парным бутстрепом.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperFeatureExtractor

from eval_smart_turn import BATCH, build_session, to_window
from eval_smart_turn_rus import load_clf, predict_complete
from semantic_vad import metrics
from semantic_vad.paths import EVAL_RESULTS_DIR

BINARY_N_CLASSES = 2


def load_val_rows(manifest: Path) -> list[dict]:
    """Строки манифеста со split == val."""
    rows = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val = [r for r in rows if r["split"] == "val"]
    if not val:
        raise ValueError(f"в {manifest} нет строк со split=val")
    return val


def wavs_of(rows: list[dict], root: Path) -> list[np.ndarray]:
    wavs = []
    for row in rows:
        wav, sr = sf.read(root / row["wav"], dtype="float32")
        if wav.ndim > 1 or sr != 16000:
            raise ValueError(
                f"{row['wav']}: ожидалось моно 16 кГц, получено {wav.ndim}x{sr}"
            )
        wavs.append(wav)
    return wavs


def baseline_probs(wavs: list[np.ndarray]) -> np.ndarray:
    """P(complete) у Smart Turn v3.2 (ONNX, окно последних 8 с)."""
    session = build_session()
    extractor = WhisperFeatureExtractor(chunk_length=8)
    scores = np.zeros(len(wavs))
    for start in range(0, len(wavs), BATCH):
        chunk = [to_window(w) for w in wavs[start : start + BATCH]]
        inputs = extractor(
            chunk,
            sampling_rate=16000,
            return_tensors="np",
            padding="max_length",
            max_length=8 * 16000,
            truncation=True,
            do_normalize=True,
        )
        out = session.run(None, {"input_features": inputs.input_features})
        scores[start : start + len(chunk)] = np.asarray(out[0]).reshape(len(chunk), -1)[
            :, 0
        ]
    return scores


def window8(wavs: list[np.ndarray], samples: int) -> list[np.ndarray]:
    return [w[-samples:] if len(w) > samples else w for w in wavs]


def score(p: np.ndarray, y: np.ndarray, labels: list[str]) -> dict:
    """Бинарные метрики + разбивка по исходным меткам манифеста."""
    pred = p >= 0.5
    out = {"global": metrics.binary_metrics(p, y, 0.5), "by_label": {}}
    for label in sorted(set(labels)):
        mask = np.array([lab == label for lab in labels])
        if not mask.any():
            continue
        out["by_label"][label] = {
            "n": int(mask.sum()),
            "mean_p_complete": float(p[mask].mean()),
            "predicted_complete_share": float(pred[mask].mean()),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="model.pt нашей бинарной модели (2 класса), можно несколько",
    )
    parser.add_argument(
        "--out-json", type=Path, default=EVAL_RESULTS_DIR / "binary_our_data.json"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    rows = load_val_rows(args.manifest)
    wavs = wavs_of(rows, args.root)
    labels = [r["label"] for r in rows]
    y = np.array([1 if lab == "complete" else 0 for lab in labels])
    print(f"{args.manifest.name}: val {len(rows)}, complete {int(y.sum())}")

    device = torch.device(args.device)
    probs: dict[str, np.ndarray] = {}
    probs["smart_turn_v3.2_zero_shot"] = baseline_probs(wavs)
    probs["trivial_always_incomplete"] = np.zeros(len(rows))

    for checkpoint in args.checkpoint:
        clf = load_clf(checkpoint, device, BINARY_N_CLASSES)
        name = checkpoint.parent.name
        probs[f"{name}_full_audio"] = predict_complete(clf, wavs, device)
        probs[f"{name}_window8"] = predict_complete(
            clf, window8(wavs, 8 * 16000), device
        )
        del clf
        if device.type == "cuda":
            torch.cuda.empty_cache()

    base = probs["smart_turn_v3.2_zero_shot"]
    report: dict = {
        "manifest": str(args.manifest),
        "n_val": len(rows),
        "complete_share": float(y.mean()),
        "models": {},
        "paired_bootstrap_vs_smart_turn": {},
    }
    for name, p in probs.items():
        report["models"][name] = score(p, y, labels)
        print(
            f"{name:44s} acc {report['models'][name]['global']['accuracy']:.4f} "
            f"f1 {report['models'][name]['global']['f1_complete']:.4f} "
            f"auc {report['models'][name]['global']['roc_auc']:.4f}"
        )
        if name not in ("smart_turn_v3.2_zero_shot", "trivial_always_incomplete"):
            report["paired_bootstrap_vs_smart_turn"][name] = metrics.paired_bootstrap(
                p, base, y, n_boot=args.n_boot
            )

    report["probs"] = {
        name: {r["seg_id"]: float(p) for r, p in zip(rows, p)}
        for name, p in probs.items()
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"сохранено: {args.out_json}")


if __name__ == "__main__":
    main()
