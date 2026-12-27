"""Перенос финальных моделей телефонии на Smart Turn rus test без подбора порогов."""

import argparse
from pathlib import Path

import numpy as np
import torch
from ablate_gigaam import RUNS, WINDOWS, file_hash, predict_windows, write_json
from eval_smart_turn_rus import predict_complete
from train_dusha import restore_eot_state

from semantic_vad.data import SAMPLE_RATE, decode_wav, load_rus_split
from semantic_vad.gigaam_classifier import EotClassifier, load_backbone, setup_lora
from semantic_vad.metrics import binary_metrics
from semantic_vad.paths import EVAL_RESULTS_DIR, SMART_TURN_TEST_RUS_DIR


def predict_transfer(checkpoint, name, waves, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["label_scheme"] != "4class" or state["pooling"] != RUNS[name][0]:
        raise ValueError(f"{checkpoint}: неверная голова или пулинг")
    clf = EotClassifier(load_backbone(), n_classes=4).to(device)
    setup_lora(clf, dropout=0.0)
    restore_eot_state(clf, state)

    def predict(chunk):
        return predict_complete(clf, chunk, device)

    full = predict(waves)
    windows = WINDOWS if name == "base" else (8,)
    return {"full": full, **dict(predict_windows(waves, full, predict, windows))}


def score_windows(predictions, labels, lengths):
    result = {}
    for key, scores in predictions.items():
        row = binary_metrics(scores, labels, thr=0.5)
        if key != "full":
            seconds = int(key.removeprefix("last_").removesuffix("s"))
            cut = lengths > seconds * SAMPLE_RATE
            row["cropped"] = {
                "n": int(cut.sum()),
                "auc_full": binary_metrics(predictions["full"][cut], labels[cut])[
                    "roc_auc"
                ],
                "auc_window": binary_metrics(scores[cut], labels[cut])["roc_auc"],
            }
        result[key] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=EVAL_RESULTS_DIR / "gigaam_ablations"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    parser.add_argument("--variants", choices=RUNS, nargs="+", default=list(RUNS))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    rows = load_rus_split(SMART_TURN_TEST_RUS_DIR)
    if len(rows) != 1468 or len({r.id for r in rows}) != len(rows):
        raise ValueError("ожидалось 1468 разных id Smart Turn rus test")
    waves = [decode_wav(r.audio) for r in rows]
    labels = np.array([r.label for r in rows])
    lengths = np.array(list(map(len, waves)))
    for seed in args.seeds:
        for name in args.variants:
            folder = args.root / str(seed) / name
            checkpoint = folder / "domain.pt"
            preds = predict_transfer(checkpoint, name, waves, torch.device(args.device))
            np.savez_compressed(
                folder / "transfer.npz", y=labels, lengths=lengths, **preds
            )
            result = {
                "checkpoint_sha256": file_hash(checkpoint),
                "n": len(rows),
                "n_complete": int(labels.sum()),
                "scores": score_windows(preds, labels, lengths),
            }
            write_json(folder / "transfer.json", result)
            print(seed, name, result["scores"]["last_8s"]["roc_auc"], flush=True)


if __name__ == "__main__":
    main()
