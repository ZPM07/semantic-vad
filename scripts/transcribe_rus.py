"""Транскрибирование rus-подвыборки бенчмарка Smart Turn внешним ASR-сервисом.

Запуск: python scripts/transcribe_rus.py [--in data/smart_turn_v3.2_test_rus] [--limit N]
Пишет transcripts.jsonl рядом с входными parquet: {id, text, endpoint_bool,
midfiller, endfiller, dataset}. Возобновляемый: уже транскрибированные id пропускаются.
Внешний ASR-сервис: адрес и ключ задаются переменными ASR_API_URL / ASR_API_KEY.
"""

import argparse
import json
import os
import sys
import urllib.request
import uuid
from pathlib import Path

import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Внешний ASR-сервис (OpenAI-совместимый /audio/transcriptions): адрес и ключ — из окружения.
API = os.environ.get("ASR_API_URL", "")
MODEL = os.environ.get("ASR_MODEL", "x5-asr-large")


def api_key() -> str:
    key = os.environ.get("ASR_API_KEY", "")
    if not key:
        raise SystemExit("Нужен внешний ASR-сервис: задайте ASR_API_URL и ASR_API_KEY")
    return key


def transcribe(key: str, wav: bytes, lang: str = "ru") -> str:
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{MODEL}\r\n'.encode(),
        f'--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\n{lang}\r\n'.encode(),
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode()
        + wav
        + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    req = urllib.request.Request(
        API,
        data=b"".join(parts),
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["text"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in", dest="src", default=PROJECT_ROOT / "data" / "smart_turn_v3.2_test_rus"
    )
    ap.add_argument(
        "--out",
        default=None,
        help="куда писать jsonl (по умолчанию <src>/transcripts.jsonl)",
    )
    ap.add_argument("--limit", type=int, default=0, help="обработать не больше N строк")
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out) if args.out else src / "transcripts.jsonl"

    parquets = sorted(src.glob("*.parquet"))
    if not parquets:
        print(f"в {src} нет parquet — сначала запустите scripts/extract_lang.py")
        return 1

    done = set()
    if out.exists():
        done = {
            json.loads(line)["id"]
            for line in out.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    key = api_key()
    total = 0
    for p in parquets:
        t = pq.read_table(p).to_pylist()
        for row in t:
            if args.limit and total >= args.limit:
                break
            if row["id"] in done:
                continue
            text = transcribe(key, row["audio"]["bytes"])
            rec = {
                k: row[k]
                for k in ("id", "endpoint_bool", "midfiller", "endfiller", "dataset")
            }
            rec["text"] = text
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total += 1
            if total % 25 == 0:
                print(f"транскрибировано: {total}", flush=True)
    print(f"ГОТОВО: +{total} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
