"""Эксперименты 1–3 на Smart Turn rus: аудио, текст, гибрид, бутстреп, разбор ошибок.

Запуск:
    uv run python scripts/eval_hybrid.py          # только val
    uv run python scripts/eval_hybrid.py --test   # один раз, после фиксации настроек

Веса слияния a, b, c всегда подбираются на val. Выход:
data/eval_results/hybrid_{val,test}.json.
"""

import argparse
import io
import json

import numpy as np
import soundfile as sf

from semantic_vad import data, metrics
from semantic_vad.fusion import apply_fusion, fit_fusion
from semantic_vad.paths import (
    EVAL_RESULTS_DIR,
    SMART_TURN_TEST_RUS_DIR,
    SMART_TURN_TRAIN_RUS_DIR,
)

SEEDS = (42, 1, 2)
AUDIO_FILES = {
    42: "gigaam_lora_r16.json",
    1: "gigaam_lora_r16_s1.json",
    2: "gigaam_lora_r16_s2.json",
}
N_BOOT = 2000


def false_complete_rate(p: np.ndarray, y: np.ndarray) -> float:
    return float((p[y == 0] >= 0.5).mean()) if (y == 0).any() else float("nan")


def describe(p: np.ndarray, y: np.ndarray) -> dict:
    m = metrics.binary_metrics(p, y)
    keys = ("accuracy", "roc_auc", "f1_complete")
    return {k: m[k] for k in keys} | {"false_complete_rate": false_complete_rate(p, y)}


def mean_delta_ci(new: list, base: list, y: np.ndarray) -> dict:
    """Парный бутстреп средней по сидам разницы new − base."""

    def delta(idx):
        yy = y[idx]
        out = {"accuracy": [], "roc_auc": [], "false_complete_rate": []}
        for p_new, p_base in zip(new, base, strict=True):
            a, b = describe(p_new[idx], yy), describe(p_base[idx], yy)
            for key in out:
                out[key].append(a[key] - b[key])
        return {k: float(np.mean(v)) for k, v in out.items()}

    rng = np.random.default_rng(42)
    point = delta(np.arange(len(y)))
    samples = [delta(rng.integers(0, len(y), len(y))) for _ in range(N_BOOT)]
    result = {}
    for key, value in point.items():
        lo, hi = np.percentile([s[key] for s in samples], metrics.CI_LEVELS)
        result[key] = {"point": value, "ci_low": float(lo), "ci_high": float(hi)}
    return result


def load_probs(split: str, ids: list[str]) -> tuple[dict, dict]:
    def vec(mapping):
        return np.array([mapping[i] for i in ids])

    audio = {}
    for seed, name in AUDIO_FILES.items():
        result = json.loads((EVAL_RESULTS_DIR / name).read_text())
        audio[seed] = vec(result[f"probs_{split}"])
    text = {}
    for path in sorted(EVAL_RESULTS_DIR.glob("text_eot_*.json")):
        text |= json.loads(path.read_text())
    return audio, {k: vec(v[f"probs_{split}"]) for k, v in text.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    split = "test" if args.test else "val"

    splits = json.loads((EVAL_RESULTS_DIR / "splits_seed42.json").read_text())
    train_rows = {r.id: r for r in data.load_rus_split(SMART_TURN_TRAIN_RUS_DIR)}
    val_rows = [train_rows[i] for i in splits["val_ids"]]
    rows = data.load_rus_split(SMART_TURN_TEST_RUS_DIR) if args.test else val_rows
    ids = [r.id for r in rows]
    y = np.array([r.label for r in rows])
    y_val = np.array([r.label for r in val_rows])

    audio_val, text_val = load_probs("val", [r.id for r in val_rows])
    audio, text = load_probs(split, ids)

    models = {f"audio_s{s}": audio[s] for s in SEEDS}
    models["audio_ensemble"] = np.mean([audio[s] for s in SEEDS], axis=0)
    models.update({f"text_{k}": v for k, v in text.items()})
    weights = {}
    for s in SEEDS:
        key = f"rubert_full_s{s}"
        weights[s] = fit_fusion(audio_val[s], text_val[key], y_val)
        models[f"hybrid_s{s}"] = apply_fusion(weights[s], audio[s], text[key])

    hybrid = [models[f"hybrid_s{s}"] for s in SEEDS]
    report = {
        "split": split,
        "n": len(rows),
        "models": {k: describe(p, y) for k, p in models.items()},
        "fusion_weights": weights,
        "hybrid_minus_audio": mean_delta_ci(hybrid, [audio[s] for s in SEEDS], y),
        "hybrid_minus_ensemble": mean_delta_ci(
            hybrid, [models["audio_ensemble"]] * len(SEEDS), y
        ),
    }

    # разбор ошибок: страты и примеры по сиду 42
    seconds = np.array([sf.info(io.BytesIO(r.audio)).duration for r in rows])
    strata = {
        "midfiller": np.array([r.midfiller for r in rows]),
        "endfiller": np.array([r.endfiller for r in rows]),
        "le8s": seconds <= 8,
        "gt8s": seconds > 8,
    }
    report["strata"] = {
        name: {
            "n": int(mask.sum()),
            **{
                m: describe(models[m][mask], y[mask])
                for m in ("audio_s42", "text_rubert_full_s42", "hybrid_s42")
            },
        }
        for name, mask in strata.items()
        if mask.any()
    }
    path = SMART_TURN_TEST_RUS_DIR if args.test else SMART_TURN_TRAIN_RUS_DIR
    lines = (path / "transcripts_gigaam.jsonl").read_text("utf-8").splitlines()
    transcripts = {r["id"]: r["text"] for r in map(json.loads, lines)}
    audio_ok = (models["audio_s42"] >= 0.5) == y
    hybrid_ok = (models["hybrid_s42"] >= 0.5) == y
    for name, mask in (
        ("fixed", ~audio_ok & hybrid_ok),
        ("broken", audio_ok & ~hybrid_ok),
    ):
        report[name] = [
            {
                "id": ids[i],
                "label": int(y[i]),
                "p_audio": float(models["audio_s42"][i]),
                "p_hybrid": float(models["hybrid_s42"][i]),
                "text": transcripts[ids[i]],
            }
            for i in np.flatnonzero(mask)
        ]

    out = EVAL_RESULTS_DIR / f"hybrid_{split}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    for name, m in report["models"].items():
        print(f"{name:24s} " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))
    for key in ("hybrid_minus_audio", "hybrid_minus_ensemble"):
        print(key, json.dumps(report[key]))
    print(f"исправлено {len(report['fixed'])}, испорчено {len(report['broken'])}")
    print("сохранено:", out)


if __name__ == "__main__":
    main()
