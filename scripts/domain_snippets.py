#!/usr/bin/env python3
"""Сниппеты для LLM-разметки end-of-turn по доменным звонкам (формат кита).

Диалог звонка = сегменты обоих каналов в хронологическом порядке (роли spk0/spk1).
Структурное правило split_for_call переносится в поле rule — манифест сверяет с ним
метку LLM. Промпт разметчика клиентоцентричен, поэтому в сниппете говорящий цели
показывается ролью «client», второй канал — «operator»; в манифесте роль остаётся
сырой spkN. set (train/val) назначается по call_id стабильно по crc32-хешу (сплит не зависит
от состава корпуса в прогоне; без утечки звонков между частями).

Вход:  data/domain_demo/segments.jsonl.
Выход: data/domain_demo/snippets_all.jsonl — сегменты с n_words >= 1.
Запуск: uv run scripts/domain_snippets.py
"""

import argparse
import json
import zlib
from pathlib import Path

from semantic_vad.dusha import build_dialogs, make_snippet
from semantic_vad.paths import DOMAIN_DEMO_DIR


def call_splits(call_ids: list[str]) -> dict[str, str]:
    """call_id -> train/val по хешу: сплит не зависит от состава корпуса в прогоне."""
    return {
        cid: ("val" if zlib.crc32(cid.encode()) % 4 == 3 else "train")
        for cid in call_ids
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DOMAIN_DEMO_DIR)
    args = ap.parse_args()

    calls = [
        json.loads(line)
        for line in open(args.root / "segments.jsonl", encoding="utf-8")
        if line.strip()
    ]
    splits = call_splits([c["call_id"] for c in calls])

    n = 0
    with open(args.root / "snippets_all.jsonl", "w", encoding="utf-8") as out:
        for call in calls:
            sn_set = splits[call["call_id"]]
            for s in call["segments"]:
                s["set"] = sn_set
            # в диалог для LLM берутся только сегменты со словами: пустые реплики
            # (дыхание, шум) засоряют контекст; правила посчитаны по полной ленте
            for dialog in build_dialogs(
                [s for s in call["segments"] if s["n_words"] >= 1]
            ).values():
                for i, target in enumerate(dialog):
                    # промпт кита клиентоцентричен: цель всегда «client», второй
                    # канал — «operator»; в манифест роль пишется сырая (spkN)
                    view = [
                        {
                            **s,
                            "role": "client"
                            if s["role"] == target["role"]
                            else "operator",
                        }
                        for s in dialog
                    ]
                    snippet = make_snippet(view, i)
                    snippet["role"] = target["role"]
                    if i + 1 < len(dialog):
                        snippet["next_role"] = dialog[i + 1]["role"]
                    snippet["rule"] = target["split"]
                    snippet["source"] = call["source"]
                    out.write(json.dumps(snippet, ensure_ascii=False) + "\n")
                    n += 1
    print(f"сниппетов: {n}")


if __name__ == "__main__":
    main()
