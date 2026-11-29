#!/usr/bin/env python3
"""Регрессия чекпойнтов DUSHa-обучения на Smart Turn rus test (бинарная задача).

Метки Smart Turn — endpoint_bool (закончил/не закончил). Наша 3-классовая голова
сводится к бинарному скору P(complete); пороги и метрики — как в базлайне
eval_smart_turn.py. Модель на этих данных не обучалась — это проверка, что
дообучение на DUSHa/домене не сломало базовое различение «реплика закончена».

Принимаются чекпойнты train_dusha.py (поле mlp_state); чекпойнты train_gigaam.py
(head_state/norm_state) — другого формата, сюда не подаются.

Запуск: uv run python scripts/eval_smart_turn_rus.py --checkpoint PATH [--checkpoint PATH ...]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from semantic_vad import data, metrics
from semantic_vad.gigaam_classifier import EotClassifier, load_backbone
from train_dusha import checkpoint_meta, load_eot_checkpoint
from semantic_vad.paths import EVAL_RESULTS_DIR, SMART_TURN_TEST_RUS_DIR

BATCH = 32


def predict_complete(clf, wavs: list[np.ndarray], device: torch.device) -> np.ndarray:
    clf.eval()
    scores = np.zeros(len(wavs))
    with torch.no_grad():
        for start in range(0, len(wavs), BATCH):
            chunk = [torch.from_numpy(w) for w in wavs[start : start + BATCH]]
            lengths = torch.tensor([w.numel() for w in chunk], device=device)
            batch = pad_sequence(chunk, batch_first=True).to(device)
            logits = clf(batch, lengths)
            probs = logits.float().softmax(-1).cpu().numpy()
            scores[start : start + len(chunk)] = probs[:, 0]
    return scores


def load_clf(checkpoint: Path, device: torch.device) -> EotClassifier:
    """Чекпойнт train_dusha.py: размер головы берётся из файла, а не из флага."""
    n_classes, _ = checkpoint_meta(checkpoint)
    backbone = load_backbone(device=str(device))
    clf = EotClassifier(backbone, freeze_backbone=True, n_classes=n_classes).to(device)
    load_eot_checkpoint(clf, checkpoint, device)
    return clf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=EVAL_RESULTS_DIR / "regression_smart_turn_rus.json",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    rows = data.load_rus_split(SMART_TURN_TEST_RUS_DIR)
    wavs = [data.decode_wav(r.audio) for r in rows]
    y = np.array([r.label for r in rows])
    print(f"Smart Turn rus test: {len(rows)} примеров, complete {int(y.sum())}")

    results = {}
    for ckpt in args.checkpoint:
        clf = load_clf(ckpt, device)
        probs = predict_complete(clf, wavs, device)
        results[ckpt.parent.name] = metrics.binary_metrics(probs, y, 0.5)
        m = results[ckpt.parent.name]
        print(
            f"{ckpt.parent.name}: acc {m['accuracy']:.4f} f1_complete {m['f1_complete']:.4f} "
            f"auc {m['roc_auc']:.4f}"
        )
        del clf

    baseline_path = EVAL_RESULTS_DIR / "baseline_smart_turn_v3.2.json"
    if baseline_path.exists():
        base = json.loads(baseline_path.read_text())
        results["baseline_smart_turn_v3.2"] = base["test"]["at_0.5"]["global"]
        print("базлайн Smart Turn v3.2:", base["test"]["at_0.5"]["global"])

    args.out_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"сохранено: {args.out_json}")


if __name__ == "__main__":
    main()
