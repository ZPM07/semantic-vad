#!/usr/bin/env python3
"""Текстовый каскад (ASR-текст → LLM-классификатор) на val-срезе манифеста.

Модель получает диалог до цели и саму цель — без реплик после (продолжение в бою
неизвестно). Метка манифеста построена ПО будущему, поэтому сравнение с ней —
верхняя граница для каскада; вторая оговорка: разметчик и каскад — одна модель.

Запуск: CLOSECHAT_BASE_URL=... uv run python scripts/eval_text_cascade.py \
        --manifest data/domain_demo/manifest.jsonl --model <имя> --out-json PATH \
        [--workers 8] [--no-think]
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx2 as httpx  # httpx v2 на PyPI называется httpx2 (2026-11)
import numpy as np
from openai import AsyncOpenAI

from dusha_label import closechat_key
from semantic_vad import metrics
from semantic_vad.cascade import DEPLOY_SYSTEM_NOTE, complete_score, deploy_user_message
from semantic_vad.dusha import SYSTEM_PROMPT, label_to_index, parse_label_response

MAX_TOKENS = 8000


async def classify_one(
    client: AsyncOpenAI,
    model: str,
    row: dict,
    extra_body: dict | None,
    retries: int = 3,
) -> dict:
    payload = {
        "seg_id": row["seg_id"],
        "class": None,
        "confidence": None,
        "error": None,
    }
    for attempt in range(retries):
        try:
            resp = await client.chat.completions.create(
                model=model,
                temperature=0,
                max_tokens=MAX_TOKENS,
                extra_body=extra_body,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT + DEPLOY_SYSTEM_NOTE},
                    {"role": "user", "content": deploy_user_message(row)},
                ],
            )
            choice = resp.choices[0] if resp.choices else None
            if choice is None:
                raise ValueError("пустой ответ API (choices=None)")
            msg = choice.message
            raw = msg.content or getattr(msg, "reasoning", None) or ""
            cls, conf, _ = parse_label_response(raw)
            payload.update({"class": cls, "confidence": conf, "error": None})
            return payload
        except Exception as exc:
            payload["error"] = f"попытка {attempt + 1}: {exc}"
            await asyncio.sleep(2**attempt)
    return payload


async def run(
    rows: list[dict], model: str, api_key: str, workers: int, extra_body: dict | None
):
    base_url = os.environ.get("CLOSECHAT_BASE_URL", "")
    if not base_url:
        raise SystemExit("адрес LLM-прокси не задан: укажите CLOSECHAT_BASE_URL")
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=httpx.Timeout(120, connect=15),
        max_retries=0,
    )
    sem = asyncio.Semaphore(workers)

    async def one(row: dict) -> dict:
        async with sem:
            out = await classify_one(client, model, row, extra_body)
            print(".", end="", file=sys.stderr, flush=True)
            return out

    return await asyncio.gather(*(one(r) for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
    ]
    val = [r for r in rows if r["split"] == "val"]
    extra_body = (
        {"chat_template_kwargs": {"enable_thinking": False}} if args.no_think else None
    )
    print(f"классификация {len(val)} строк моделью {args.model}", file=sys.stderr)
    results = asyncio.run(
        run(val, args.model, closechat_key(), args.workers, extra_body)
    )

    failed = [r for r in results if r["class"] is None]
    by_id = {r["seg_id"]: r for r in results}
    ok_rows = [r for r in val if by_id[r["seg_id"]]["class"] is not None]
    ok_res = [by_id[r["seg_id"]] for r in ok_rows]
    y4 = np.array([r["label"] for r in ok_rows])

    # 3-классовая схема (wait→incomplete) — метка каскада против метки манифеста
    pred3 = np.array([label_to_index(r["class"]) for r in ok_res])
    y3 = np.array([label_to_index(label) for label in y4])
    agree3 = float((pred3 == y3).mean())
    # бинарная complete-vs-rest — в метриках сравнения с остальными моделями
    yb = (y4 == "complete").astype(int)
    score = np.array([complete_score(r["class"], r["confidence"]) for r in ok_res])
    binary = metrics.binary_metrics(score, yb)

    report = {
        "model": args.model,
        "protocol": "текст без будущего (deploy-промпт), метка манифеста построена по будущему",
        "manifest": str(args.manifest),
        "n_val": len(val),
        "n_failed": len(failed),
        "agreement_3class": agree3,
        "binary_complete": binary,
        "probs": {r["seg_id"]: float(s) for r, s in zip(ok_rows, score, strict=True)},
        "confusion_3class_vs_llm": metrics.multiclass_metrics(
            np.eye(3, dtype=float)[pred3], y3
        )["confusion"],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(
        f"готово: 3-класс согласие {agree3:.4f}; бинарные acc {binary['accuracy']:.4f} "
        f"F1 {binary['f1_complete']:.4f} AUC {binary['roc_auc']:.4f}; отказов {len(failed)}"
    )
    print(f"сохранено: {args.out_json}")


if __name__ == "__main__":
    main()
