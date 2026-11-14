#!/usr/bin/env python3
"""Датасет end-of-turn по доменным звонкам: сниппеты + метки LLM + правила.

Метка: приоритет у LLM (labels_all.jsonl от dusha_label.py --input); если её нет,
берётся структурное правило сегмента (поле rule, split_for_call), пока оно не
«other». Правила сверяются с метками LLM — расхождение печатается в отчёте.

Вход (в data/domain_demo): snippets_all.jsonl, labels_all.jsonl (опционально), segments.jsonl.
Выход: manifest.jsonl, report.json (+ agreement rule/LLM).
Запуск: uv run scripts/domain_manifest.py
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from semantic_vad.dusha import build_report, manifest_row
from semantic_vad.paths import DOMAIN_DEMO_DIR


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DOMAIN_DEMO_DIR)
    args = ap.parse_args()

    snips = [
        json.loads(line)
        for line in open(args.root / "snippets_all.jsonl", encoding="utf-8")
        if line.strip()
    ]
    labels = {}
    labels_path = args.root / "labels_all.jsonl"
    if labels_path.exists():
        for line in open(labels_path, encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                if rec.get("class"):
                    labels[rec["id"]] = rec
    segs = {}
    for line in open(args.root / "segments.jsonl", encoding="utf-8"):
        if line.strip():
            for s in json.loads(line)["segments"]:
                segs[s["seg_id"]] = s

    rows = []
    disagree: dict[tuple[str, str], int] = defaultdict(int)
    agree = 0
    llm_labeled = rule_labeled = skipped = 0
    llm_conf: list[float] = []
    with open(args.root / "manifest.jsonl", "w", encoding="utf-8") as f:
        for s in snips:
            lab = labels.get(s["id"])
            rule = s.get("rule", "other")
            if lab:
                llm_labeled += 1
                if lab.get("confidence") is not None:
                    llm_conf.append(lab["confidence"])
                if rule != "other":
                    if lab["class"] == rule:
                        agree += 1
                    else:
                        disagree[(rule, lab["class"])] += 1
            elif rule != "other":
                lab = {"class": rule, "confidence": None, "reason": f"rule:{rule}"}
                rule_labeled += 1
            else:
                skipped += 1
                continue
            row = manifest_row(s, lab, segs.get(s["id"]))
            row["source"] = s.get("source")
            row["rule"] = rule
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)

    report = build_report(rows)
    report["confidence_mean_llm"] = (
        round(sum(llm_conf) / len(llm_conf), 3) if llm_conf else None
    )
    report["llm_labeled"] = llm_labeled
    report["rule_labeled"] = rule_labeled
    report["skipped_wo_label"] = skipped
    rule_candidates = agree + sum(disagree.values())
    report["rule_vs_llm"] = {
        "compared": rule_candidates,
        "agreement": round(agree / rule_candidates, 3) if rule_candidates else None,
        "top_disagreements": [
            {"rule": rule_cls, "llm": llm_cls, "n": n}
            for (rule_cls, llm_cls), n in sorted(
                disagree.items(), key=lambda kv: -kv[1]
            )[:10]
        ],
    }
    with open(args.root / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
