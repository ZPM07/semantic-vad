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
from pathlib import Path

import httpx2 as httpx  # httpx v2 на PyPI называется httpx2 (2026-11)
from openai import AsyncOpenAI

from semantic_vad.dusha import SYSTEM_PROMPT, build_user_message, parse_label_response
from semantic_vad.paths import DUSHA_DIR

BASE_URL = os.environ.get("CLOSECHAT_BASE_URL", "https://closechat.kadnk.ru/api/v1")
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
    sem: asyncio.Semaphore,
    max_tokens: int,
    retries: int = 3,
) -> dict:
    async with sem:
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
                    payload["error"] = f"попытка {attempt + 1}: content=None (finish={choice.finish_reason})"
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
    # внутренние ретраи SDK отключены — ретраит только label_one
    client = AsyncOpenAI(
        base_url=BASE_URL,
        api_key=api_key,
        timeout=httpx.Timeout(300, connect=15),
        max_retries=0,
    )
    sem = asyncio.Semaphore(workers)
    done_n = failed = 0
    with open(output_path, "a", encoding="utf-8") as out:
        for chunk_start in range(0, len(snippets), workers):
            chunk = snippets[chunk_start : chunk_start + workers]
            results = await asyncio.gather(
                *(label_one(client, model, s, sem, max_tokens) for s in chunk)
            )
            for r in results:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            done_n += len(chunk)
            failed += sum(1 for r in results if not r["class"])
            if done_n % (workers * 10) < workers:
                print(
                    f"[{done_n}/{len(snippets)}] ошибок: {failed}",
                    file=sys.stderr,
                    flush=True,
                )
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
    args = p.parse_args()

    input_path = args.input or DUSHA_DIR / "snippets_all.jsonl"
    output_path = args.output or DUSHA_DIR / "labels_all.jsonl"
    api_key = args.api_key or closechat_key()
    asyncio.run(
        run(
            input_path,
            output_path,
            args.model,
            api_key,
            args.workers,
            args.limit,
            args.max_tokens,
        )
    )


if __name__ == "__main__":
    main()
