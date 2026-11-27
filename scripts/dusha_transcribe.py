#!/usr/bin/env python3
"""Транскрибация записей DUSHa локальным GigaAM (/spt?words=true) с word-таймстампами.

Вход:  wav16k/<split>/<id>.wav (выход dusha_extract.py).
Выход: stt/<id>.json — {id, channels: {client: {text, word_timestamps_raw}}},
       word_timestamps_raw — список [{word, start, end}] (формат чтения кита).
Возобновление: готовые stt/*.json пропускаются.
Запуск: uv run scripts/dusha_transcribe.py [--workers 4] [--limit N]
"""

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2 as httpx  # httpx v2 на PyPI называется httpx2 (2026-11)

from semantic_vad.paths import DUSHA_DIR

# Локальный GigaAM-сервис /spt: адрес задаётся окружением, в публичном репо его нет.
URL = os.environ.get("GIGAAM_SPT_URL", "http://localhost:8080/spt")


def transcribe_one(client: httpx.Client, wav_path: Path) -> dict:
    with open(wav_path, "rb") as f:
        resp = client.post(
            URL,
            params={"words": "true"},
            files={"file": (wav_path.name, f, "audio/wav")},
        )
    resp.raise_for_status()
    words = resp.json()
    if not isinstance(words, list):
        raise ValueError(f"ожидался список слов, получен ответ: {str(words)[:120]}")
    # GigaAM /spt?words=true отдаёт ключ «text»; в формате кита — «word»
    words = [{"word": w["text"], "start": w["start"], "end": w["end"]} for w in words]
    return {
        "word_timestamps_raw": words,
        "text": " ".join(w["word"] for w in words),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DUSHA_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    wavs = sorted((args.root / "wav16k").glob("*/*.wav"))
    if args.limit:
        wavs = wavs[: args.limit]
    out_dir = args.root / "stt"
    out_dir.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    stats = {"done": 0, "skip": 0, "err": 0, "t0": time.time()}

    def process(wav_path: Path) -> None:
        rid = wav_path.stem
        dst = out_dir / f"{rid}.json"
        if dst.is_file():
            with lock:
                stats["skip"] += 1
            return
        try:
            with httpx.Client(timeout=httpx.Timeout(600, connect=15)) as client:
                channel = transcribe_one(client, wav_path)
        except Exception as exc:
            with lock:
                stats["err"] += 1
            print(f"ошибка {rid}: {exc}", flush=True)
            return
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"id": rid, "channels": {"client": channel}}, ensure_ascii=False
            ),
            encoding="utf-8",
        )
        tmp.rename(dst)
        with lock:
            stats["done"] += 1
            n = stats["done"]
            if n % 200 == 0:
                rate = n / (time.time() - stats["t0"])
                print(
                    f"готово {n} (пропуск {stats['skip']}, ошибок {stats['err']}), {rate:.1f} зап/с",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(process, wavs))
    print(f"готово {stats['done']}, пропуск {stats['skip']}, ошибок {stats['err']}")


if __name__ == "__main__":
    main()
