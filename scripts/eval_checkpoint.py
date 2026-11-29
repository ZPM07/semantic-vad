#!/usr/bin/env python3
"""Оценка сохранённого чекпойнта EoT-модели на val-части манифеста формата кита.

Чекпойнт — model.pt от train_dusha.py (LoRA + MLP-голова). Размер головы и схема
меток берутся из самого чекпойнта, чтобы голова и разметка не разошлись.

Запуск: uv run python scripts/eval_checkpoint.py --checkpoint PATH --manifest PATH
        --root PATH [--batch 16] [--out-json PATH] [--device cuda]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from semantic_vad import metrics
from semantic_vad.dusha import LABEL_SCHEMES, LABEL_SCHEME_CLASSES
from semantic_vad.gigaam_classifier import EotClassifier, ctc_vocab, load_backbone
from train_dusha import checkpoint_meta, eval_probs, load_eot_checkpoint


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
    n_classes, scheme = checkpoint_meta(args.checkpoint)
    # eval_probs берёт схему меток из args: источник правды — чекпойнт, а не флаг
    args.label_scheme = scheme
    backbone = load_backbone(device=str(device))
    clf = EotClassifier(backbone, freeze_backbone=True, n_classes=n_classes).to(device)
    load_eot_checkpoint(clf, args.checkpoint, device)

    vocab, _ = ctc_vocab()
    label_of = LABEL_SCHEMES[scheme]
    y = np.array([label_of(r["label"]) for r in rows])
    probs = eval_probs(clf, rows, args.root, vocab, device, args)
    m = metrics.multiclass_metrics(probs, y, n_classes=n_classes)
    print(
        f"{args.checkpoint.name}: val n={len(rows)} схема {scheme} acc {m['accuracy']:.4f} "
        f"macro-F1 {m['macro_f1']:.4f}"
    )
    print(
        f"confusion (истина: {', '.join(LABEL_SCHEME_CLASSES[scheme])}):",
        m["confusion"],
    )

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
