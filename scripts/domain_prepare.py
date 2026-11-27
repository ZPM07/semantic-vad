#!/usr/bin/env python3
"""Доменная подготовка демо-датасетов (DataHive, InfoBayAI) для end-of-turn.

Двухканальные звонки: каждый канал — спикер (spk0/spk1). Каналы приводятся к
16 кГц моно, транскрибируются /spt?words=true чанками ≤45 с (сервис падает на
длинных аудио) с резом по тишине и сдвигом word-таймстампов, режутся Silero VAD
(параметры кита), сегменты обоих каналов смешиваются в хронологию звонка, и
split_for_call размечает границы хода структурными правилами.

Вход:  data/datahive_ru_sample/preview/*.mp3 (stereo), data/infobay_ru_dual_sample/*/.
Выход: data/domain_demo/{wav16k,stt,vad_segments}/ + segments.jsonl
       (одна строка на звонок: call_id, source, sample_rate, duration, segments).
Возобновление: звонки, уже представленные в segments.jsonl, пропускаются.
Запуск: uv run scripts/domain_prepare.py [--source all|datahive|infobay] [--limit N]
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import httpx2 as httpx  # httpx v2 на PyPI называется httpx2 (2026-11)
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from semantic_vad.domain import chunk_bounds, shift_words, split_for_call
from semantic_vad.dusha import segment_text
from semantic_vad.paths import DATA_DIR, DOMAIN_DEMO_DIR

# Локальный GigaAM-сервис /spt: адрес задаётся окружением, в публичном репо его нет.
URL = os.environ.get("GIGAAM_SPT_URL", "http://localhost:8080/spt")
SAMPLE_RATE = 16000
# /spt стабильно отвечает 200 до 45 с, на 55+ отвечает 500 (проверено на боевом сервисе)
MAX_CHUNK_S = 45.0
MIN_CHUNK_S = 15.0
PROB_THRESHOLD = 0.5
MIN_SILENCE_MS = 200
MIN_SPEECH_MS = 250
PAD_MS = 30
MAX_SPEECH_S = 15.0

VAD_PARAMS = {
    "silero_version": "6.2.3",
    "prob_threshold": PROB_THRESHOLD,
    "min_silence_duration_ms": MIN_SILENCE_MS,
    "min_speech_duration_ms": MIN_SPEECH_MS,
    "speech_pad_ms": PAD_MS,
    "max_speech_duration_s": MAX_SPEECH_S,
}


def datahive_calls() -> list[dict]:
    preview = DATA_DIR / "datahive_ru_sample" / "preview"
    return [
        {
            "call_id": f"dh_{p.stem}",
            "source": "datahive",
            "kind": "stereo",
            "path": str(p),
        }
        for p in sorted(preview.glob("*.mp3"))
    ]


def infobay_calls() -> list[dict]:
    root = DATA_DIR / "infobay_ru_dual_sample"
    return [
        {
            "call_id": f"ib_{d.name.replace(' ', '')}",
            "source": "infobay",
            "kind": "dual",
            "path": str(d),
        }
        for d in sorted(root.glob("Sample*"))
    ]


def to_wav16k(src: Path, role: str, dst: Path, chan: int) -> None:
    """Любой вход (mp3/wav, mono/stereo) — в моно 16 кГц; chan — номер канала источника."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-af",
            f"pan=mono|c0=c{chan},aformat=channel_layouts=mono",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
    )


def loudness_profile(samples) -> list[tuple[float, float]]:
    frame = int(0.05 * SAMPLE_RATE)
    n = len(samples) // frame
    rms = (samples[: n * frame].reshape(n, frame) ** 2).mean(axis=1) ** 0.5
    return [(round(i * 0.05, 3), float(v)) for i, v in enumerate(rms)]


def transcribe_channel(client: httpx.Client, wav_path: Path) -> list[dict]:
    samples, _ = sf.read(wav_path, dtype="float32")
    duration = len(samples) / SAMPLE_RATE
    bounds = chunk_bounds(
        duration, loudness_profile(samples), max_s=MAX_CHUNK_S, min_s=MIN_CHUNK_S
    )
    words: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (a, b) in enumerate(bounds):
            chunk = Path(tmp) / f"chunk_{i:03d}.wav"
            sf.write(
                chunk, samples[int(a * SAMPLE_RATE) : int(b * SAMPLE_RATE)], SAMPLE_RATE
            )
            words_raw = _post_words(client, chunk)
            if words_raw is None:
                # 5xx: делим пополам и расшифровываем половинки; отказ половинки — ошибка
                mid = (a + b) / 2
                halves = []
                for lo, hi in ((a, mid), (mid, b)):
                    sub = Path(tmp) / f"chunk_{i:03d}_{lo:.0f}.wav"
                    sf.write(
                        sub,
                        samples[int(lo * SAMPLE_RATE) : int(hi * SAMPLE_RATE)],
                        SAMPLE_RATE,
                    )
                    part = _post_words(client, sub)
                    if part is None:
                        raise RuntimeError(
                            f"GigaAM /spt keeps failing on chunk {a:.0f}-{b:.0f}s"
                        )
                    halves.extend(part)
                words_raw = halves
            words.extend(shift_words(words_raw, a))
    words.sort(key=lambda w: w["start"])
    return words


def _post_words(client: httpx.Client, chunk: Path) -> list[dict] | None:
    """Слова чанка; None — серверная ошибка (5xx), чтобы вызывающий разбил чанк."""
    with open(chunk, "rb") as f:
        resp = client.post(
            URL, params={"words": "true"}, files={"file": (chunk.name, f, "audio/wav")}
        )
    if resp.status_code >= 500:
        return None
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list):
        raise ValueError(f"ожидался список слов, получен ответ: {str(payload)[:120]}")
    # GigaAM /spt?words=true отдаёт ключ «text»; в формате кита — «word»
    return [{"word": w["text"], "start": w["start"], "end": w["end"]} for w in payload]


def cut_segments(
    wav_path: Path, call_id: str, role: str, words: list[dict], model, out_root: Path
) -> list[dict]:
    wav, _ = sf.read(wav_path, dtype="float32")
    tensor = torch.from_numpy(wav).to("cuda" if torch.cuda.is_available() else "cpu")
    stamps = get_speech_timestamps(
        tensor,
        model,
        sampling_rate=SAMPLE_RATE,
        threshold=PROB_THRESHOLD,
        min_silence_duration_ms=MIN_SILENCE_MS,
        min_speech_duration_ms=MIN_SPEECH_MS,
        speech_pad_ms=PAD_MS,
        max_speech_duration_s=MAX_SPEECH_S,
        return_seconds=False,
    )
    segments = []
    for st in stamps:
        start_s, end_s = st["start"] / SAMPLE_RATE, st["end"] / SAMPLE_RATE
        text, n_words = segment_text(words, start_s, end_s)
        seg_id = f"{call_id}__{role}__{int(start_s * 1000):07d}"
        rel = f"vad_segments/{call_id}/{role}/seg_{int(start_s * 1000):07d}.wav"
        out = out_root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, wav[st["start"] : st["end"]], SAMPLE_RATE)
        segments.append(
            {
                "seg_id": seg_id,
                "call_id": call_id,
                "role": role,
                "wav": rel,
                "start": round(start_s, 3),
                "end": round(end_s, 3),
                "duration": round(end_s - start_s, 3),
                "text": text,
                "n_words": n_words,
                "vad_params": VAD_PARAMS,
            }
        )
    return segments


def prepare_call(call: dict, client: httpx.Client, model, out_root: Path) -> dict:
    channels = {"stereo": ["spk0", "spk1"], "dual": ["spk0", "spk1"]}[call["kind"]]
    all_segments: list[dict] = []
    duration = 0.0
    for role in channels:
        wav16 = out_root / "wav16k" / f"{call['call_id']}__{role}.wav"
        if not wav16.exists():
            src = Path(call["path"])
            if call["kind"] == "dual":
                # оба файла уже моно: канал всегда 0, иначе pan заглушит дорожку
                src = src / f"SPEAKER_0{channels.index(role)}.wav"
                chan = 0
            else:
                chan = channels.index(role)
            tmp_wav = wav16.with_suffix(".part.wav")
            to_wav16k(src, role, tmp_wav, chan)
            tmp_wav.rename(wav16)  # resume по exists() не увидит оборванный ffmpeg
        stt_path = out_root / "stt" / f"{call['call_id']}__{role}.json"
        words: list[dict] = []
        if stt_path.exists():
            words = json.loads(stt_path.read_text())["word_timestamps_raw"]
        if not words:
            # нет файла или пустая расшифровка (заглушённый канал) — пересобрать
            words = transcribe_channel(client, wav16)
            stt_path.parent.mkdir(parents=True, exist_ok=True)
            stt_path.write_text(
                json.dumps({"word_timestamps_raw": words}, ensure_ascii=False),
                encoding="utf-8",
            )
        segs = cut_segments(wav16, call["call_id"], role, words, model, out_root)
        all_segments.extend(segs)
        duration = max(duration, sf.info(wav16).duration)
    all_segments.sort(key=lambda s: s["start"])
    split_for_call({"call_id": call["call_id"], "segments": all_segments})
    for s in all_segments:
        s.pop("vad_params", None)
    return {
        "call_id": call["call_id"],
        "source": call["source"],
        "sample_rate": SAMPLE_RATE,
        "duration": round(duration, 3),
        "segments": all_segments,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=("all", "datahive", "infobay"), default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DOMAIN_DEMO_DIR)
    args = ap.parse_args()

    calls = {
        "all": datahive_calls() + infobay_calls(),
        "datahive": datahive_calls(),
        "infobay": infobay_calls(),
    }[args.source]
    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)
    seg_file = out_root / "segments.jsonl"
    done = set()
    if seg_file.exists():
        for line in seg_file.open(encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["call_id"])

    model = load_silero_vad().to("cuda" if torch.cuda.is_available() else "cpu")
    n = 0
    with (
        httpx.Client(timeout=httpx.Timeout(600.0, connect=15.0)) as client,
        seg_file.open("a", encoding="utf-8") as out,
    ):
        for call in calls:
            if call["call_id"] in done:
                continue
            if args.limit and n >= args.limit:
                break
            row = prepare_call(call, client, model, out_root)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            n += 1
            print(
                f"[{n}] {call['call_id']}: сегментов {len(row['segments'])}, {row['duration']:.0f} с",
                flush=True,
            )
    print(f"готово: {n} звонков")


if __name__ == "__main__":
    main()
