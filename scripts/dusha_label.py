#!/usr/bin/env python3
"""Разметка сниппетов DUSHa на 4 класса end-of-turn через closechat (OpenAI-совместимый API).

Промпт, форматы входа/выхода — как в agent-kit label_eot.py (SYSTEM_PROMPT без правок).
Ключ берётся из ~/.local/share/opencode/auth.json (провайдер closechat) или --api-key.

Вход:  snippets_all.jsonl (сниппеты из dusha_snippets.py).
Выход: labels_all.jsonl — {id, class, confidence, reason, raw, error}.
Возобновление: id с выставленной class пропускаются; строки с ошибкой будут перечитаны.
Запуск: uv run scripts/dusha_label.py [--workers 8] [--limit N] [--model ...]
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx2 as httpx  # httpx v2 на PyPI называется httpx2 (2026-11)
from openai import AsyncOpenAI

from semantic_vad.dusha import SYSTEM_PROMPT, build_user_message, parse_label_response
from semantic_vad.paths import DUSHA_DIR

# OpenAI-совместимый LLM-прокси организации: адрес задаётся окружением,
# в публичном репозитории его нет.
BASE_URL = os.environ.get("CLOSECHAT_BASE_URL", "")
DEFAULT_MODEL = "Qwen3.8-Flash-Next-FP8"


def closechat_key() -> str:
    auth = json.loads(
        (Path.home() / ".local/share/opencode/auth.json").read_text(encoding="utf-8")
    )
    key = auth.get("closechat", {}).get("key")
    if not key:
        raise SystemExit(
            "closechat-ключа нет в ~/.local/share/opencode/auth.json и --api-key не задан"
        )
    return key


def load_done(output_path: Path) -> set[str]:
    """Id, уже размеченные успешно (перезапуск не долбит их заново)."""
    if not output_path.is_file():
        return set()
    done = set()
    with open(output_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("class"):
                done.add(rec["id"])
    return done


async def label_one(
    client: AsyncOpenAI,
    model: str,
    snippet: dict,
    max_tokens: int,
    extra_body: dict | None = None,
    retries: int = 3,
) -> dict:
    payload = {
        "id": snippet.get("id"),
        "class": None,
        "confidence": None,
        "reason": None,
        "raw": None,
        "error": None,
    }
    for attempt in range(retries):
        try:
            resp = await client.chat.completions.create(
                model=model,
                temperature=0,
                max_tokens=max_tokens,
                extra_body=extra_body,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_message(snippet)},
                ],
            )
            choice = resp.choices[0] if resp.choices else None
            if choice is None:
                raise ValueError("пустой ответ API (choices=None)")
            msg = choice.message
            raw = msg.content or getattr(msg, "reasoning", None) or ""
            if not msg.content:
                # reasoning-модель израсходовала бюджет на рассуждение:
                # пробуем достать готовый JSON прямо из reasoning
                payload["error"] = (
                    f"попытка {attempt + 1}: content=None (finish={choice.finish_reason})"
                )
            payload["raw"] = raw[:1000]
            cls, conf, reason = parse_label_response(raw)
            payload["class"], payload["confidence"], payload["reason"] = (
                cls,
                conf,
                reason,
            )
            payload["error"] = None
            return payload
        except Exception as exc:
            payload["error"] = f"попытка {attempt + 1}: {exc}"
            await asyncio.sleep(2**attempt)
    return payload


async def run(
    input_path: Path,
    output_path: Path,
    model: str,
    api_key: str,
    workers: int,
    limit: int,
    max_tokens: int,
    extra_body: dict | None = None,
) -> None:
    snippets = [
        json.loads(line) for line in open(input_path, encoding="utf-8") if line.strip()
    ]
    done = load_done(output_path)
    snippets = [s for s in snippets if s["id"] not in done]
    if limit:
        snippets = snippets[:limit]
    print(
        f"к разметке {len(snippets)} (уже готово {len(done)})",
        file=sys.stderr,
        flush=True,
    )

    # read-таймаут обязателен: closechat умеет держать 200 OK без байтов;
    # без reasoning ответ ~2 с, 60 с — с большим запасом, висячий коннект
    # ретраится быстро; внутренние ретраи SDK отключены — ретраит только label_one
    client = AsyncOpenAI(
        base_url=BASE_URL,
        api_key=api_key,
        timeout=httpx.Timeout(60, connect=15),
        max_retries=0,
    )
    # Непрерывный пул воркеров (не чанки gather): единичный зависший запрос
    # closechat не блокирует всю пачку до таймаута.
    queue: asyncio.Queue[dict] = asyncio.Queue()
    for s in snippets:
        queue.put_nowait(s)
    total = len(snippets)
    done_n = failed = 0
    with open(output_path, "a", encoding="utf-8") as out:

        async def worker() -> None:
            nonlocal done_n, failed
            while True:
                try:
                    snippet = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                r = await label_one(
                    client, model, snippet, max_tokens=max_tokens, extra_body=extra_body
                )
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                out.flush()
                done_n += 1
                failed += 0 if r["class"] else 1
                if done_n % 500 == 0:
                    rate = done_n / max(time.monotonic() - started, 1e-9)
                    print(
                        f"[{done_n}/{total}] ошибок: {failed}, {rate * 3600:.0f}/ч",
                        file=sys.stderr,
                        flush=True,
                    )

        started = time.monotonic()
        await asyncio.gather(*(worker() for _ in range(workers)))
    print(f"Готово. Размечено {done_n - failed}, не удалось: {failed}", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--api-key", default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--max-tokens",
        type=int,
        default=8000,
        help="бюджет с учётом reasoning (~5k токенов на сниппет у Qwen3.8-Flash-Next)",
    )
    p.add_argument(
        "--no-think",
        action="store_true",
        help="отключить размышления модели (chat_template_kwargs.enable_thinking=false): "
        "ответ ~16 токенов вместо ~5k, быстрее на порядок",
    )
    args = p.parse_args()

    if not BASE_URL:
        raise SystemExit(
            "адрес LLM-прокси не задан: укажите CLOSECHAT_BASE_URL "
            "(OpenAI-совместимый базовый путь /api/v1)"
        )

    input_path = args.input or DUSHA_DIR / "snippets_all.jsonl"
    output_path = args.output or DUSHA_DIR / "labels_all.jsonl"
    api_key = args.api_key or closechat_key()
    extra_body = (
        {"chat_template_kwargs": {"enable_thinking": False}} if args.no_think else None
    )
    asyncio.run(
        run(
            input_path,
            output_path,
            args.model,
            api_key,
            args.workers,
            args.limit,
            args.max_tokens,
            extra_body,
        )
    )


if __name__ == "__main__":
    main()
