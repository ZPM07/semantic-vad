#!/usr/bin/env python3
"""Сводная таблица бинарной задачи (complete против остального) на нашей разметке.

Собирает вероятности complete из результатов прогонов (probs у бинарных скриптов,
первый столбец probs_val у 3-классовых), добавляет базлайны без модели — тривиальный
большинства и тишину (semantic_vad.baselines) — и считает метрики и спаренный
бутстреп разностей. Порог моделей 0.5; для тишины две точки: домашний порог
продакшена 0,3 с и лучший порог по train.

Запуск: uv run python scripts/compare_sota_our_data.py --dataset domain
        uv run python scripts/compare_sota_our_data.py --dataset dusha
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from semantic_vad import metrics
from semantic_vad.baselines import PRODUCTION_SILENCE_S, best_threshold, silence_scores
from semantic_vad.paths import DATA_DIR, EVAL_RESULTS_DIR

# результаты по датасетам: бинарные прогоны (probs) и 3-классовые (probs_val[:,0])
BINARY_SOURCES = {
    "domain": ["binary_domain_val.json"],
    "dusha": ["binary_dusha_val.json"],
}
# прогоны текстового каскада: probs уже готовые {seg_id: P(complete)}; файла нет — пропускаем
CASCADE_SOURCES = {
    "domain": ["cascade_flash_domain_val.json", "cascade_27b_domain_val.json"],
    "dusha": ["cascade_flash_dusha_val.json"],
}
MULTI_SOURCES = {
    "domain": {
        "gigaam_domain_lora_v2.json": "gigaam_domain_v2_3class",
        "dusha_ckpt_on_domain_val.json": "gigaam_dusha_3class→domain",
    },
    "dusha": {
        "gigaam_dusha_lora.json": "gigaam_dusha_3class",
    },
}
MANIFESTS = {
    "domain": (DATA_DIR / "domain_demo" / "manifest.jsonl", DATA_DIR / "domain_demo"),
    "dusha": (DATA_DIR / "dusha" / "manifest_10h.jsonl", DATA_DIR / "dusha"),
}


def collect_probs(dataset: str) -> dict[str, dict[str, float]]:
    """Имя модели → {seg_id: вероятность complete} из файлов прогонов датасета."""
    probs: dict[str, dict[str, float]] = {}
    for name in BINARY_SOURCES[dataset]:
        blob = json.loads((EVAL_RESULTS_DIR / name).read_text(encoding="utf-8"))
        for model, per_seg in blob["probs"].items():
            probs[model] = per_seg
    for name, label in MULTI_SOURCES[dataset].items():
        blob = json.loads((EVAL_RESULTS_DIR / name).read_text(encoding="utf-8"))
        probs[label] = {seg: p[0] for seg, p in blob["probs_val"].items()}
    for name in CASCADE_SOURCES[dataset]:
        path = EVAL_RESULTS_DIR / name
        if not path.exists():
            print(f"пропущен (нет файла): {name}", file=sys.stderr)
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        probs[f"cascade[{blob['model']}]"] = blob["probs"]
    return probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(BINARY_SOURCES))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    manifest, _ = MANIFESTS[args.dataset]
    all_rows = [
        json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
    ]
    rows = [r for r in all_rows if r["split"] == "val"]
    train = [r for r in all_rows if r["split"] == "train"]
    y = np.array([1 if r["label"] == "complete" else 0 for r in rows])
    ids = [r["seg_id"] for r in rows]

    probs = collect_probs(args.dataset)
    gap = silence_scores(rows)
    # тишина: непрерывная оценка для AUC (inf → максимум+1, порядок тот же, JSON конечен)
    finite_max = float(np.nanmax(gap[np.isfinite(gap)]))
    capped = np.where(np.isfinite(gap), gap, finite_max + 1.0)
    probs["silence_gap_auc"] = dict(zip(ids, map(float, capped), strict=True))

    table: dict[str, dict] = {}
    tuned_thr, _ = best_threshold(
        silence_scores(train),
        np.array([1 if r["label"] == "complete" else 0 for r in train]),
    )
    pos_of = {seg: i for i, seg in enumerate(ids)}
    for name, per_seg in probs.items():
        pos = [pos_of[k] for k in ids if k in per_seg]
        p = np.array([per_seg[ids[i]] for i in pos])
        table[name] = metrics.binary_metrics(p, y[pos])
    for name, thr in (
        ("silence_prod_0.3s", PRODUCTION_SILENCE_S),
        ("silence_tuned", tuned_thr),
    ):
        table[name] = metrics.binary_metrics(capped, y, thr=thr)
        table[name]["threshold"] = float(thr)

    # для спаренных разностей: точки тишины как бинарное правило (порог уже вшит в 0/1)
    boot_probs = dict(probs)
    for name, thr in (
        ("silence_prod_0.3s", PRODUCTION_SILENCE_S),
        ("silence_tuned", tuned_thr),
    ):
        boot_probs[name] = {
            i: (1.0 if s >= thr else 0.0) for i, s in zip(ids, capped, strict=True)
        }
    ref_name = "smart_turn_v3.2_zero_shot"
    boot_vs_smart = {}
    for name in probs:
        if name == ref_name:
            continue
        # спаренный бутстреп — по пересечению строк модели и эталона
        pos = [
            i
            for i, k in enumerate(ids)
            if k in boot_probs[name] and k in probs[ref_name]
        ]
        common = [ids[i] for i in pos]
        boot_vs_smart[name] = metrics.paired_bootstrap(
            np.array([boot_probs[name][k] for k in common]),
            np.array([probs[ref_name][k] for k in common]),
            y[pos],
            args.n_boot,
        )

    report = {
        "dataset": args.dataset,
        "manifest": str(manifest),
        "n_val": len(rows),
        "complete_share": float(y.mean()),
        "silence_tuned_threshold_s": float(tuned_thr),
        "metrics": table,
        "paired_bootstrap_vs_smart_turn": boot_vs_smart,
    }
    print(f"датасет {args.dataset}: val n={len(rows)}, доля complete {y.mean():.3f}")
    for name, m in sorted(table.items(), key=lambda kv: -(kv[1]["roc_auc"] or 0)):
        print(
            f"{name:32s} acc {m['accuracy']:.4f} F1 {m['f1_complete']:.4f} "
            f"AUC {m['roc_auc']:.4f} thr {m['threshold']:.4g}"
        )
    print("\nΔ (модель − Smart Turn), 95% ДИ (спаренный бутстреп):")
    for name, b in boot_vs_smart.items():
        parts = []
        for key, short in (
            ("delta_accuracy", "Δacc"),
            ("delta_f1_complete", "ΔF1"),
            ("delta_roc_auc", "ΔAUC"),
        ):
            d = b[key]
            parts.append(
                f"{short} {d['point']:+.4f} [{d['ci_low']:+.4f},{d['ci_high']:+.4f}]"
            )
        print(f"{name:32s} " + "  ".join(parts))
    out = args.out_json or EVAL_RESULTS_DIR / f"sota_binary_{args.dataset}.json"
    out.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(f"\nсохранено: {out}")


if __name__ == "__main__":
    main()
