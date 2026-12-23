"""Текст и гибрид «аудио + текст» на нашей разметке: DUSHa и телефония.

Аудио не нужно: расшифровки берутся из манифестов, вероятности аудиомоделей — из
binary_{dusha,domain}_val.json. Файлы ищутся на канонических местах
(data/dusha/, data/domain_demo/, data/eval_results/), затем в корне data/.

Запуск (domain для RuBERT требует готовой модели dusha с тем же сидом и входом):
    uv run python scripts/text_hybrid_our_data.py train --dataset dusha --model tiny2 --seed 42 1 2
    uv run python scripts/text_hybrid_our_data.py train --dataset domain --model tiny2 --seed 42 1 2
    uv run python scripts/text_hybrid_our_data.py report   # слияние, метрики, интервалы
    uv run python scripts/text_hybrid_our_data.py audit    # аудит данных и утечек
    uv run python scripts/text_hybrid_our_data.py summary  # конфигурации и метрики запусков

Протокол:
- метка — complete против остального, как у бинарных аудиомоделей;
- val не участвует в обучении текста: эпоха выбирается на 10% звонков train;
- веса слияния подбираются по фолдам, сгруппированным по звонку (на телефонии —
  «без одного звонка»); так же калибруется аудио, чтобы не принять
  исправление порога за пользу текста;
- бутстреп ресемплирует звонки целиком;
- на телефонии те же предсказания проверяются ещё и по поведенческой метке (кто
  заговорил следующим): она, в отличие от метки LLM, поставлена не по тексту.
"""

import argparse
import hashlib
import inspect
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from semantic_vad import metrics
from semantic_vad.domain import behavior_label
from semantic_vad.fusion import apply_fusion, fit_fusion, logit
from semantic_vad.paths import (
    DATA_DIR,
    DOMAIN_DEMO_DIR,
    DUSHA_DIR,
    EVAL_RESULTS_DIR,
    WEIGHTS_DIR,
)

SEEDS = (42, 1, 2)
MODELS = {"tiny2": ("rubert-tiny2", 5e-5), "base": ("rubert-base", 2e-5)}
MANIFESTS = {
    "dusha": (DUSHA_DIR / "manifest_10h.jsonl", DATA_DIR / "manifest_10h.jsonl"),
    "domain": (DOMAIN_DEMO_DIR / "manifest.jsonl", DATA_DIR / "manifest.jsonl"),
}
# первая модель — основная (лучшая по ROC AUC на своём наборе), вторая — проверка
AUDIO = {
    "dusha": {"audio": "gigaam_eot_binary_dusha_lora_best_full_audio"},
    "domain": {
        "audio": "gigaam_eot_binary_domain_lora_best_full_audio",
        "audio_v2": "gigaam_eot_binary_domain_lora_v2_best_full_audio",
    },
}
VARIANTS = ("norm", "punct", "context")
KEYS = ("accuracy", "roc_auc", "f1_complete", "false_complete_rate")
N_BOOT = 2000
PREFIX = re.compile(r"^\[\w+, [\d.]+ с\] ?")


def first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError(f"нет ни одного из файлов: {', '.join(map(str, paths))}")


def strip_prefix(turn: str) -> str:
    """Убирает «[роль, длительность]»: модель должна видеть только слова."""
    return PREFIX.sub("", turn)


def normalize(text: str) -> str:
    """Строчные буквы без пунктуации — как у расшифровок Smart Turn."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def make_text(row: dict, variant: str) -> str:
    target = strip_prefix(row["target"])
    if variant == "punct":
        return target
    if variant == "context":
        turns = [normalize(strip_prefix(t)) for t in row["context"][-3:]]
        return " [SEP] ".join([*turns, normalize(target)])
    return normalize(target)


def load_rows(dataset: str) -> tuple[list[dict], list[dict]]:
    path = first_existing(*MANIFESTS[dataset])
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    if {r["call_id"] for r in train} & {r["call_id"] for r in val}:
        raise ValueError("звонки пересекаются между train и val")
    return train, val


def labels(rows: list[dict]) -> np.ndarray:
    return np.array([int(r["label"] == "complete") for r in rows])


def result_path(dataset: str, model: str, variant: str, seed: int) -> Path:
    return EVAL_RESULTS_DIR / f"text_{dataset}_{model}_{variant}_s{seed}.json"


def checkpoint_dir(dataset: str, model: str, variant: str, seed: int) -> Path:
    return WEIGHTS_DIR / f"text_{dataset}_{model}_{variant}_s{seed}"


def start_weights(dataset: str, model: str, variant: str, seed: int) -> Path:
    """Телефония дообучается с модели DUSHa — та же схема, что у аудио."""
    if dataset == "domain":
        return checkpoint_dir("dusha", model, variant, seed)
    return WEIGHTS_DIR / MODELS[model][0]


def dev_split(train: list[dict]) -> tuple[list[dict], list[dict]]:
    """10% звонков train — для выбора эпохи."""
    groups = [r["call_id"] for r in train]
    splitter = GroupShuffleSplit(1, test_size=0.1, random_state=42)
    fit_idx, dev_idx = next(splitter.split(train, groups=groups))
    return [train[i] for i in fit_idx], [train[i] for i in dev_idx]


def run_config(dataset: str, model: str, variant: str, seed: int) -> dict:
    """Конфигурация запуска: значения берутся из кода, которым модель обучается."""
    config = {"dataset": dataset, "model": model, "variant": variant}
    if model == "tfidf":
        return config | {"features": "word 1-2 + char_wb 2-5, min_df=2", "C": 1.0}
    from semantic_vad.text_classifier import MAX_TOKENS, train_rubert

    defaults = {
        k: v.default
        for k, v in inspect.signature(train_rubert).parameters.items()
        if k in ("epochs", "batch", "patience")
    }
    start = start_weights(dataset, model, variant, seed)
    return (
        config
        | defaults
        | {
            "seed": seed,
            "lr": MODELS[model][1],
            "weight_decay": 1e-2,
            "grad_clip": 1.0,
            "warmup_share": 0.1,
            "max_tokens": MAX_TOKENS,
            "init": start.name,
            "dev_share_of_train_calls": 0.1,
            "select_by": "roc_auc on dev",
        }
    )


def cmd_train(args) -> None:
    train, val = load_rows(args.dataset)
    val_texts = [make_text(r, args.variant) for r in val]
    if args.model == "tfidf":
        from semantic_vad.text_classifier import build_tfidf

        model = build_tfidf().fit(
            [make_text(r, args.variant) for r in train], labels(train)
        )
        probs, info = model.predict_proba(val_texts)[:, 1], {}
    else:
        import torch

        from semantic_vad.text_classifier import predict_rubert, train_rubert

        fit, dev = dev_split(train)
        key = (args.model, args.variant, args.seed)
        start = start_weights(args.dataset, *key)
        if not start.exists():
            raise SystemExit(f"нет исходных весов: {start}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer, model, info = train_rubert(
            [make_text(r, args.variant) for r in fit],
            labels(fit),
            [make_text(r, args.variant) for r in dev],
            labels(dev),
            args.seed,
            device,
            lr=MODELS[args.model][1],
            path=start,
        )
        probs = predict_rubert(tokenizer, model, val_texts, device)
        if args.dataset == "dusha":  # с этих весов стартует телефония
            directory = checkpoint_dir(args.dataset, *key)
            model.save_pretrained(directory)
            tokenizer.save_pretrained(directory)
    config = run_config(args.dataset, args.model, args.variant, args.seed)
    out = (
        {"config": config}
        | info
        | {
            "probs_val": {
                r["seg_id"]: float(p) for r, p in zip(val, probs, strict=True)
            }
        }
    )
    path = result_path(args.dataset, args.model, args.variant, args.seed)
    path.write_text(json.dumps(out, ensure_ascii=False))
    m = metrics.binary_metrics(probs, labels(val))
    print(f"{path.name}: acc {m['accuracy']:.4f} AUC {m['roc_auc']:.4f}")


def train_seeds(args) -> None:
    """Сиды по очереди в одном процессе: запуск Python дороже обучения на телефонии."""
    for seed in args.seed:
        cmd_train(argparse.Namespace(**vars(args) | {"seed": seed}))


def cmd_audit(_args) -> None:
    """Состав выборок, пересечения train/val и хеши входных файлов."""
    report = {}
    for dataset in MANIFESTS:
        train, val = load_rows(dataset)
        fit, dev = dev_split(train)
        parts = {"train": train, "val": val, "train_fit": fit, "train_dev": dev}
        seen = {make_text(r, "norm") for r in train}
        probs = first_existing(
            EVAL_RESULTS_DIR / f"binary_{dataset}_val.json",
            DATA_DIR / f"binary_{dataset}_val.json",
        )
        inputs = (first_existing(*MANIFESTS[dataset]), probs)
        report[dataset] = {
            "inputs_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs
            },
            "parts": {
                name: {
                    "n": len(rows),
                    "calls": len({r["call_id"] for r in rows}),
                    "labels": dict(sorted(Counter(r["label"] for r in rows).items())),
                    "hours": round(sum(r["duration"] for r in rows) / 3600, 3),
                    "empty_texts": sum(not make_text(r, "norm") for r in rows),
                    "with_context": sum(bool(r["context"]) for r in rows),
                }
                for name, rows in parts.items()
            },
            "cross_split_calls": len(
                {r["call_id"] for r in train} & {r["call_id"] for r in val}
            ),
            "cross_split_seg_ids": len(
                {r["seg_id"] for r in train} & {r["seg_id"] for r in val}
            ),
            "val_texts_seen_in_train": sum(make_text(r, "norm") in seen for r in val),
        }
        if dataset == "domain":
            known = [b for r in val if (b := behavior_label(r)) is not None]
            report[dataset]["behavior_label_val"] = {
                "n": len(known),
                "complete": sum(known),
            }
    path = EVAL_RESULTS_DIR / "text_data_audit.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print("сохранено:", path)


def cmd_summary(_args) -> None:
    """Конфигурации и метрики всех запусков без поэкземплярных вероятностей."""
    runs = {}
    for dataset in MANIFESTS:
        _, val = load_rows(dataset)
        y, ids = labels(val), [r["seg_id"] for r in val]
        for model in ("tfidf", *MODELS):
            for variant in VARIANTS:
                for seed in SEEDS:
                    path = result_path(dataset, model, variant, seed)
                    if not path.exists():
                        continue
                    run = json.loads(path.read_text())
                    saved = run.pop("probs_val")
                    probs = np.array([saved[i] for i in ids])
                    config = run_config(dataset, model, variant, seed)
                    runs[path.stem] = {"config": config} | run
                    runs[path.stem]["val"] = metrics.binary_metrics(probs, y)
    path = EVAL_RESULTS_DIR / "text_runs_our_data.json"
    path.write_text(json.dumps(runs, ensure_ascii=False, indent=1))
    print(f"{len(runs)} запусков, сохранено: {path}")


def weighted_metrics(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Метрики KEYS для каждой строки весов w (выборки × клипы); связи учтены."""
    pred, pos = p >= 0.5, y == 1
    total, n_pos = w.sum(1), w[:, pos].sum(1)
    n_neg = total - n_pos
    tp, fp = w[:, pred & pos].sum(1), w[:, pred & ~pos].sum(1)
    _, group = np.unique(p, return_inverse=True)
    order = np.argsort(group, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(group[order]) > 0])
    wp = np.add.reduceat((w * pos)[:, order], starts, axis=1)
    wn = np.add.reduceat((w * ~pos)[:, order], starts, axis=1)
    below = np.cumsum(wn, axis=1) - wn
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (wp * (below + wn / 2)).sum(1) / (n_pos * n_neg)
        f1 = 2 * tp / (tp + fp + n_pos)
        return np.stack([(tp + n_neg - fp) / total, auc, f1, fp / n_neg], axis=1)


def call_weights(calls: np.ndarray, n_boot: int = N_BOOT) -> np.ndarray:
    """Первая строка — исходная выборка, дальше ресемплы звонков целиком."""
    _, idx = np.unique(calls, return_inverse=True)
    n = idx.max() + 1
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=n_boot)
    return np.vstack([np.ones(n), counts])[:, idx].astype(float)


def describe(ps: list[np.ndarray], y: np.ndarray) -> dict:
    w = np.ones((1, len(y)))
    values = np.mean([weighted_metrics(p, y, w)[0] for p in ps], axis=0)
    return dict(zip(KEYS, map(float, values), strict=True))


def compare(new: list, base: list, y: np.ndarray, w: np.ndarray) -> dict:
    """Средняя по сидам разность new − base с 95% интервалом."""
    d = np.mean(
        [
            weighted_metrics(a, y, w) - weighted_metrics(b, y, w)
            for a, b in zip(new, base, strict=True)
        ],
        axis=0,
    )
    lo, hi = np.nanpercentile(d[1:], metrics.CI_LEVELS, axis=0)
    return {
        k: {"point": float(d[0, i]), "ci_low": float(lo[i]), "ci_high": float(hi[i])}
        for i, k in enumerate(KEYS)
    }


def folds(calls: np.ndarray):
    n = min(len(np.unique(calls)), 10)
    return list(GroupKFold(n).split(calls, groups=calls))


def cross_calibrate(p: np.ndarray, y: np.ndarray, splits) -> np.ndarray:
    """Калибровка одного источника (a, c) теми же фолдами, что и слияние."""
    out = np.empty(len(y))
    for fit, held in splits:
        model = LogisticRegression(C=np.inf, max_iter=5000)
        model.fit(logit(p[fit])[:, None], y[fit])
        out[held] = model.predict_proba(logit(p[held])[:, None])[:, 1]
    return out


def cross_fuse(p_audio, p_text, y, splits) -> tuple[np.ndarray, list[dict]]:
    out, weights = np.empty(len(y)), []
    for fit, held in splits:
        w = fit_fusion(p_audio[fit], p_text[fit], y[fit])
        out[held] = apply_fusion(w, p_audio[held], p_text[held])
        weights.append(w)
    return out, weights


def report_dataset(dataset: str) -> dict:
    train, val = load_rows(dataset)
    y, ids = labels(val), [r["seg_id"] for r in val]
    calls = np.array([r["call_id"] for r in val])
    splits, w = folds(calls), call_weights(calls)
    name = f"binary_{dataset}_val.json"
    blob = json.loads(
        first_existing(EVAL_RESULTS_DIR / name, DATA_DIR / name).read_text()
    )
    seen = {make_text(r, "norm") for r in train}
    unseen = np.array([make_text(r, "norm") not in seen for r in val])

    smart = np.array([blob["probs"]["smart_turn_v3.2_zero_shot"][i] for i in ids])
    models = {
        "always_incomplete": describe([np.zeros(len(y))], y),
        "smart_turn_zero_shot": describe([smart], y),
    }
    audio, calibrated = {}, {}
    for key, source in AUDIO[dataset].items():
        audio[key] = np.array([blob["probs"][source][i] for i in ids])
        calibrated[key] = cross_calibrate(audio[key], y, splits)
        models[key] = describe([audio[key]], y)
        models[f"{key}_calibrated"] = describe([calibrated[key]], y)

    comparisons, unseen_part, by_call, fusion = {}, {}, {}, {}
    behavior = {}
    if dataset == "domain":
        raw = [behavior_label(r) for r in val]
        known = np.array([b is not None for b in raw])
        y_b = np.array([b for b in raw if b is not None])
        w_b, splits_b = call_weights(calls[known]), folds(calls[known])
        behavior = {
            "n": int(known.sum()),
            "complete_share": float(y_b.mean()),
            "agreement_with_llm": float((y_b == y[known]).mean()),
            "llm_label_as_score": describe([y[known].astype(float)], y_b),
            "smart_turn_zero_shot": describe([smart[known]], y_b),
            "audio_calibrated": describe([calibrated["audio"][known]], y_b),
        }
    base = [calibrated["audio"]]
    unseen_part["audio_calibrated"] = describe([base[0][unseen]], y[unseen])
    for model in ("tfidf", *MODELS):
        seeds = SEEDS[:1] if model == "tfidf" else SEEDS
        for variant in VARIANTS:
            paths = [result_path(dataset, model, variant, s) for s in seeds]
            if not any(p.exists() for p in paths):
                continue  # вариант не обучался; неполный набор сидов — ошибка чтения
            text = []
            for path in paths:
                probs = json.loads(path.read_text())["probs_val"]
                text.append(np.array([probs[i] for i in ids]))
            tag = f"{model}_{variant}"
            models[f"text_{tag}"] = describe(text, y)
            text_cal = [cross_calibrate(t, y, splits) for t in text]
            models[f"text_{tag}_calibrated"] = describe(text_cal, y)
            for key in audio:
                fused = [cross_fuse(audio[key], t, y, splits) for t in text]
                hybrid = [p for p, _ in fused]
                suffix = "" if key == "audio" else f"+{key}"
                models[f"hybrid_{tag}{suffix}"] = describe(hybrid, y)
                n = len(hybrid)
                pair = f"hybrid_{tag}{suffix} - "
                comparisons[pair + f"{key}_calibrated"] = compare(
                    hybrid, [calibrated[key]] * n, y, w
                )
                comparisons[pair + key] = compare(hybrid, [audio[key]] * n, y, w)
                if key != "audio":
                    continue
                comparisons[pair + "text_calibrated"] = compare(hybrid, text_cal, y, w)
                comparisons[f"text_{tag}_calibrated - audio_calibrated"] = compare(
                    text_cal, base * n, y, w
                )
                if behavior:
                    behavior[f"text_{tag}_calibrated"] = describe(
                        [t[known] for t in text_cal], y_b
                    )
                    behavior[f"hybrid_{tag}"] = describe(
                        [h[known] for h in hybrid], y_b
                    )
                    behavior[f"hybrid_{tag} - audio_calibrated"] = compare(
                        [h[known] for h in hybrid], [base[0][known]] * n, y_b, w_b
                    )
                    # то же, но веса слияния и калибровка подобраны по этой метке
                    refit = [
                        cross_fuse(audio[key][known], t[known], y_b, splits_b)[0]
                        for t in text
                    ]
                    refit_audio = cross_calibrate(audio[key][known], y_b, splits_b)
                    behavior[f"refit hybrid_{tag} - audio_calibrated"] = compare(
                        refit, [refit_audio] * n, y_b, w_b
                    )
                fusion[tag] = {
                    k: float(np.mean([f[k] for _, ws in fused for f in ws]))
                    for k in "abc"
                }
                unseen_part[f"hybrid_{tag}"] = describe(
                    [h[unseen] for h in hybrid], y[unseen]
                )
                unseen_part[f"hybrid_{tag} - audio_calibrated"] = compare(
                    [h[unseen] for h in hybrid],
                    [base[0][unseen]] * n,
                    y[unseen],
                    call_weights(calls[unseen]),
                )
                if dataset == "domain":
                    by_call[tag] = {
                        c: {"n": int((calls == c).sum())}
                        | {
                            k: describe([h[calls == c] for h in hybrid], y[calls == c])[
                                k
                            ]
                            - describe([base[0][calls == c]], y[calls == c])[k]
                            for k in ("accuracy", "roc_auc")
                        }
                        for c in np.unique(calls).tolist()
                    }
    return {
        "n_val": len(val),
        "n_calls": len(np.unique(calls)),
        "complete_share": float(y.mean()),
        "n_folds": len(splits),
        "models": models,
        "comparisons": comparisons,
        "fusion_weights_mean": fusion,
        "unseen_text": {"n": int(unseen.sum())} | unseen_part,
        "delta_by_call": by_call,
        "behavior_label": behavior,
    }


def cmd_report(_args) -> None:
    report = {d: report_dataset(d) for d in MANIFESTS}
    path = EVAL_RESULTS_DIR / "hybrid_our_data.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    for dataset, r in report.items():
        print(f"\n== {dataset}: n={r['n_val']}, звонков {r['n_calls']}")
        for name, m in r["models"].items():
            print(f"{name:38s} " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))
        print("веса слияния:", json.dumps(r["fusion_weights_mean"]))
        for title, part in (
            ("все", r["comparisons"]),
            ("без повторов", r["unseen_text"]),
            ("поведение", r["behavior_label"]),
        ):
            print(f"-- разности, п.п. ({title})")
            for name, c in part.items():
                if isinstance(c, float | int):
                    print(name, round(c, 3))
                elif " - " not in name:
                    print(
                        f"{name:38s} " + "  ".join(f"{k} {v:.3f}" for k, v in c.items())
                    )
                else:
                    print(
                        f"{name:58s} "
                        + "  ".join(
                            f"{k} {100 * v['point']:+.1f} "
                            f"[{100 * v['ci_low']:+.1f}; {100 * v['ci_high']:+.1f}]"
                            for k, v in c.items()
                        )
                    )
        for tag, c in r["delta_by_call"].items():
            print(tag, {k: round(100 * v["roc_auc"], 1) for k, v in c.items()})
    print("сохранено:", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    train = sub.add_parser("train")
    train.add_argument("--dataset", choices=MANIFESTS, required=True)
    train.add_argument("--model", choices=("tfidf", *MODELS), required=True)
    train.add_argument("--variant", choices=VARIANTS, default="norm")
    train.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=[42])
    train.set_defaults(func=train_seeds)
    sub.add_parser("report").set_defaults(func=cmd_report)
    sub.add_parser("audit").set_defaults(func=cmd_audit)
    sub.add_parser("summary").set_defaults(func=cmd_summary)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
