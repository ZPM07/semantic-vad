#!/usr/bin/env python3
"""Чекпойнты GigaAM в нативном протоколе бенчмарка (окно последних 8 с) + сравнение с базлайном.

Нативный протокол нужен, чтобы не выигрывать за счёт более длинного входа:
модель получает последние 8 с (усечение без паддинга — как window8 в
eval_binary_our_data.py; паддинг нулями слева — часть препроцессинга ONNX,
для нашей модели он сместил бы позиции). Отдельно считается подмножество
записей короче 8 с — там усечение ничего не меняет.

Строка published_v32_gpu_our_rerun (прокат GPU-сборки ONNX) снималась в
окружении с onnxruntime-gpu и в этом скрипте не пересчитывается: она
переносится из ранее зафиксированного артефакта.

Чекпойнты — формата train_dusha.py (mlp_state); чекпойнты train_gigaam.py
отклоняются на загрузке.

Запуск: uv run python scripts/eval_protocol_8s.py --checkpoint PATH [--checkpoint PATH ...]
Выход: data/eval_results/protocol_8s_window_ours.json (зафиксированный
артефакт protocol_8s_window.json скрипт не перезаписывает)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval_smart_turn import WINDOW_SAMPLES
from semantic_vad import data, metrics
from semantic_vad.gigaam_classifier import EotClassifier, load_backbone
from semantic_vad.paths import EVAL_RESULTS_DIR, SMART_TURN_TEST_RUS_DIR
from train_dusha import checkpoint_meta, load_eot_checkpoint

BATCH = 32


def predict_complete(clf, wavs: list[np.ndarray], device: torch.device) -> np.ndarray:
    """P(complete) по окнам 8 с: softmax головы, колонка complete."""
    clf.eval()
    scores = np.zeros(len(wavs))
    with torch.no_grad():
        for start in range(0, len(wavs), BATCH):
            chunk = [torch.from_numpy(w) for w in wavs[start : start + BATCH]]
            lengths = torch.tensor([w.numel() for w in chunk], device=device)
            batch = torch.nn.utils.rnn.pad_sequence(chunk, batch_first=True).to(device)
            logits = clf(batch, lengths)
            probs = logits.float().softmax(-1).cpu().numpy()
            scores[start : start + len(chunk)] = probs[:, 0]
    return scores


def load_clf(checkpoint: Path, device: torch.device) -> EotClassifier:
    n_classes, _ = checkpoint_meta(checkpoint)
    backbone = load_backbone(device=str(device))
    clf = EotClassifier(backbone, freeze_backbone=True, n_classes=n_classes).to(device)
    load_eot_checkpoint(clf, checkpoint, device)
    return clf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument(
        "--baseline-json",
        type=Path,
        default=EVAL_RESULTS_DIR / "baseline_smart_turn_v3.2.json",
        help="артефакт eval_smart_turn.py: откуда брать поэкземплярные вероятности базлайна",
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    rows = data.load_rus_split(SMART_TURN_TEST_RUS_DIR)
    full = [data.decode_wav(r.audio) for r in rows]
    windows = [w[-WINDOW_SAMPLES:] if len(w) > WINDOW_SAMPLES else w for w in full]
    y = np.array([r.label for r in rows])
    short = np.array([len(w) <= WINDOW_SAMPLES for w in full])
    print(
        f"test rus: {len(rows)} примеров, complete {int(y.sum())}, "
        f"короче 8 с: {int(short.sum())}"
    )

    if not args.baseline_json.exists():
        raise SystemExit(
            f"нет файла базлайна {args.baseline_json}: сначала запустите "
            "uv run python scripts/eval_smart_turn.py"
        )
    baseline_scores = np.array(
        [
            json.loads(args.baseline_json.read_text(encoding="utf-8"))["probs_test"][
                r.id
            ]
            for r in rows
        ]
    )

    out: dict = {
        "protocol": (
            f"наша модель ({', '.join(c.parent.name for c in args.checkpoint)}) "
            "на последних 8 с — протокол базлайна Smart Turn"
        ),
        "n_test": len(rows),
        "n_short_le_8s": int(short.sum()),
        "baseline_json": str(args.baseline_json),
    }
    for ckpt in args.checkpoint:
        clf = load_clf(ckpt, device)
        scores = predict_complete(clf, windows, device)
        name = ckpt.parent.name
        out[f"{name}_8s_test"] = metrics.binary_metrics(scores, y)
        out[f"{name}_8s_le8s"] = metrics.binary_metrics(scores[short], y[short])
        out[f"{name}_paired_vs_baseline"] = metrics.paired_bootstrap(
            scores, baseline_scores, y, args.n_boot, args.seed
        )
        del clf
        m, s = out[f"{name}_8s_test"], out[f"{name}_8s_le8s"]
        print(
            f"{name}: acc {m['accuracy']:.4f} f1 {m['f1_complete']:.4f} "
            f"auc {m['roc_auc']:.4f} | ≤8 с: acc {s['accuracy']:.4f} "
            f"f1 {s['f1_complete']:.4f} auc {s['roc_auc']:.4f}"
        )
        for key, d in out[f"{name}_paired_vs_baseline"].items():
            print(
                f"    {key}: {d['point']:+.5f} "
                f"[{d['ci_low']:+.5f}, {d['ci_high']:+.5f}]"
            )
    out["baseline_8s_test"] = metrics.binary_metrics(baseline_scores, y)
    out["baseline_8s_le8s"] = metrics.binary_metrics(baseline_scores[short], y[short])

    out_json = args.out_json or EVAL_RESULTS_DIR / "protocol_8s_window_ours.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"сохранено: {out_json}")


if __name__ == "__main__":
    main()
