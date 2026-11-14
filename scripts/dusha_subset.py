#!/usr/bin/env python3
"""10-часовое подмножество манифеста DUSHa для первой тренировки.

Отбор по часам целевых сегментов (то, что реально видит модель), единица
отбора — запись (call_id): все сниппеты записи попадают целиком, контексты
не рвутся и записи не утекают между train/val. Класс берётся из метки LLM,
доли классов — по квотам ниже: DUSHa на ~85% complete, и случайная выборка
не даёт редким классам набраться; квоты поднимают backchannel/incomplete.
Недостающие редкие классы добираются объёмом остальных (квоты — потолок,
не гарантия).

Вход:  manifest.jsonl (полная разметка).
Выход: manifest_10h.jsonl + report_10h.json (включая протокол отбора).
Запуск: uv run scripts/dusha_subset.py [--train-hours 9] [--val-hours 1]
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from semantic_vad.dusha import build_report
from semantic_vad.paths import DUSHA_DIR

# желаемые доли часов по классам; недостающие перераспределяются пропорционально
CLASS_QUOTAS = {"complete": 0.45, "incomplete": 0.30, "backchannel": 0.20, "wait": 0.05}


def load_calls(manifest_path: Path) -> dict[str, dict[str, list[dict]]]:
    """Записи пула: split -> call_id -> строки манифеста строки записи."""
    calls: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    dropped = 0
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("duration") is None:
                dropped += 1
                continue
            calls[row["split"]][row["call_id"]].append(row)
    if dropped:
        print(f"строки без duration (пропущены): {dropped}")
    return calls


def call_class(rows: list[dict]) -> str:
    """Класс записи — большинство меток её сниппетов (записей >1 сниппета ~6%).

    При равенстве голосов класс выбирается детерминированно (по алфавиту),
    иначе набор подмножества не воспроизводится по seed.
    """
    labels = [r["label"] for r in rows]
    return min(set(labels), key=lambda c: (-labels.count(c), c))


def call_hours(rows: list[dict]) -> float:
    return sum(r["duration"] for r in rows) / 3600.0


def pick(calls: dict[str, list[dict]], hours: float, rng: random.Random) -> list[str]:
    """call_id до набора квоты: редкие классы сначала, излишек — остальным."""
    by_class: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for call_id, rows in calls.items():
        by_class[call_class(rows)].append((call_id, call_hours(rows)))
    pools = {c: sorted(v, key=lambda _: rng.random()) for c, v in by_class.items()}
    pool_hours = {c: sum(h for _, h in v) for c, v in pools.items()}
    targets = dict.fromkeys(CLASS_QUOTAS, 0.0)
    # редкие (малый пул относительно квоты) — сначала, они гарантированно целы
    order = sorted(CLASS_QUOTAS, key=lambda c: pool_hours.get(c, 0.0) / CLASS_QUOTAS[c])
    for cls in order:
        targets[cls] = min(hours * CLASS_QUOTAS[cls], pool_hours.get(cls, 0.0))
    leftover = hours - sum(targets.values())
    growable = {c: pool_hours.get(c, 0.0) - targets[c] for c in CLASS_QUOTAS}
    grow_sum = sum(v for v in growable.values() if v > 0)
    if grow_sum > 0:
        for cls, spare in growable.items():
            if spare > 0:
                targets[cls] += leftover * spare / grow_sum
    chosen: list[str] = []
    for cls in order:
        acc = 0.0
        for call_id, h in pools.get(cls, []):
            if acc >= targets[cls]:
                break
            chosen.append(call_id)
            acc += h
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DUSHA_DIR)
    ap.add_argument("--train-hours", type=float, default=9.0)
    ap.add_argument("--val-hours", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pools = load_calls(args.root / "manifest.jsonl")
    rng = random.Random(args.seed)
    rows: list[dict] = []
    protocol: dict[str, dict] = {}
    for split, budget in (("train", args.train_hours), ("val", args.val_hours)):
        chosen = pick(pools.get(split, {}), budget, rng)
        for call_id in chosen:
            rows.extend(pools[split][call_id])
        got_hours = sum(call_hours(pools[split][c]) for c in chosen)
        protocol[split] = {
            "budget_hours": budget,
            "chosen_calls": len(chosen),
            "actual_hours": round(got_hours, 3),
            "pool_hours": round(sum(map(call_hours, pools.get(split, {}).values())), 1),
        }
    rows.sort(key=lambda r: r["seg_id"])

    report = build_report(rows)
    report["subset"] = {"seed": args.seed, "quotas": CLASS_QUOTAS, "splits": protocol}
    hours_by_class: dict[str, float] = defaultdict(float)
    for r in rows:
        hours_by_class[r["label"]] += r["duration"] / 3600.0
    report["subset"]["hours_by_class"] = {
        k: round(v, 2) for k, v in sorted(hours_by_class.items())
    }

    out_manifest = args.root / "manifest_10h.jsonl"
    with open(out_manifest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (args.root / "report_10h.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"{out_manifest.name}: {len(rows)} строк, "
        f"{sum(hours_by_class.values()):.2f} ч речи, классы: {dict(report['classes'])}"
    )
    print(json.dumps(protocol, ensure_ascii=False))


if __name__ == "__main__":
    main()
