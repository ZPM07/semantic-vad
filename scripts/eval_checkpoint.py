#!/usr/bin/env python3
"""Оценка сохранённого чекпойнта EoT-модели на val-части манифеста формата кита.

Чекпойнт — model.pt от train_dusha.py (LoRA + MLP-голова). Метрики: 3-классовые
(complete/incomplete/backchannel, wait слит с incomplete), как при обучении.

Запуск: uv run python scripts/eval_checkpoint.py --checkpoint PATH --manifest PATH
        --root PATH [--batch 16] [--out-json PATH] [--device cuda]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from semantic_vad import metrics
from semantic_vad.dusha import label_to_index
from semantic_vad.gigaam_classifier import EotClassifier, ctc_vocab, load_backbone
from train_dusha import N_CLASSES, eval_probs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["split"] == "val"
    ]
    if not rows:
        raise ValueError("в манифесте нет строк split=val")

    device = torch.device(args.device)
    backbone = load_backbone(device=str(device))
    clf = EotClassifier(backbone, freeze_backbone=True, n_classes=N_CLASSES).to(device)
    init = torch.load(args.checkpoint, weights_only=False, map_location=device)
    clf.mlp.load_state_dict(init["mlp_state"])
    clf.load_state_dict(init["lora_state"], strict=False)

    vocab, _ = ctc_vocab()
    y = np.array([label_to_index(r["label"]) for r in rows])
    probs = eval_probs(clf, rows, args.root, vocab, device, args)
    m = metrics.multiclass_metrics(probs, y, n_classes=N_CLASSES)
    print(
        f"{args.checkpoint.name}: val n={len(rows)} acc {m['accuracy']:.4f} "
        f"macro-F1 {m['macro_f1']:.4f}"
    )
    print("confusion (истина: complete/incomplete/backchannel):", m["confusion"])

    result = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "n_val": len(rows),
        "metrics": m,
        "probs_val": {r["seg_id"]: [float(x) for x in p] for r, p in zip(rows, probs)},
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf-8"
        )
        print(f"сохранено: {args.out_json}")


if __name__ == "__main__":
    main()
