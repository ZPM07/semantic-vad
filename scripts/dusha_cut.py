#!/usr/bin/env python3
"""Нарезка записей DUSHa Silero VAD (параметры и форматы — как в agent-kit).

Пороги кита: prob 0.5, min_silence 200 мс, min_speech 250 мс, pad 30 мс, max 15 с.
Роль одна — client (DUSHa: одиночные реплики, операторских дорожек нет).

Вход:  wav16k/<split>/<id>.wav + stt/<id>.json.
Выход: vad_segments/<split>/<id>/client/seg_###.wav + vad_segments/segments.jsonl
       (поля кита: seg_id, set, call_id, role, wav, start, end, duration, text,
        n_words, vad_params).
Возобновление: записи, уже представленные в segments.jsonl, пропускаются.
Запуск: uv run scripts/dusha_cut.py [--limit N]
"""

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from semantic_vad.dusha import segment_text
from semantic_vad.paths import DUSHA_DIR

PROB_THRESHOLD = 0.5
MIN_SILENCE_MS = 200
MIN_SPEECH_MS = 250
PAD_MS = 30
MAX_SPEECH_S = 15.0

VAD_PARAMS = {
    "silero_version": "6.2.3",
    "prob_threshold": PROB_THRESHOLD,
    "min_speech_duration_ms": MIN_SPEECH_MS,
    "min_silence_duration_ms": MIN_SILENCE_MS,
    "speech_pad_ms": PAD_MS,
    "max_speech_duration_s": MAX_SPEECH_S,
}


def done_ids(segments_path: Path) -> set[str]:
    if not segments_path.is_file():
        return set()
    return {
        json.loads(line)["call_id"]
        for line in open(segments_path, encoding="utf-8")
        if line.strip()
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DUSHA_DIR)
    ap.add_argument("--limit", type=int, default=0, help="новых записей за прогон")
    args = ap.parse_args()

    out = args.root / "vad_segments"
    out.mkdir(parents=True, exist_ok=True)
    segments_path = out / "segments.jsonl"
    processed = done_ids(segments_path)

    wavs = sorted((args.root / "wav16k").glob("*/*.wav"))
    todo = [w for w in wavs if w.stem not in processed]
    if args.limit:
        todo = todo[: args.limit]
    print(f"записей всего {len(wavs)}, к нарезке {len(todo)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_silero_vad().to(device)
    sr = 16000
    n_total = 0
    with open(segments_path, "a", encoding="utf-8") as rows_out:
        for i, wav_path in enumerate(todo, 1):
            rid = wav_path.stem
            split = wav_path.parent.name
            stt_path = args.root / "stt" / f"{rid}.json"
            words: list[dict] = []
            if stt_path.is_file():
                raw = json.loads(stt_path.read_text(encoding="utf-8"))["channels"][
                    "client"
                ]["word_timestamps_raw"]
                words = json.loads(raw) if isinstance(raw, str) else raw
            else:
                print(f"нет stt для {rid}, сегменты будут без текста", flush=True)

            wav, sr = sf.read(wav_path, dtype="float32")
            ts = get_speech_timestamps(
                torch.from_numpy(wav).to(device),
                model,
                threshold=PROB_THRESHOLD,
                sampling_rate=sr,
                min_speech_duration_ms=MIN_SPEECH_MS,
                min_silence_duration_ms=MIN_SILENCE_MS,
                speech_pad_ms=PAD_MS,
                max_speech_duration_s=MAX_SPEECH_S,
                return_seconds=True,
            )
            seg_dir = out / split / rid / "client"
            seg_dir.mkdir(parents=True, exist_ok=True)
            for j, t in enumerate(ts):
                start, end = round(t["start"], 3), round(t["end"], 3)
                seg_id = f"{rid}__client__{int(round(start * 1000)):07d}"
                text, n_words = segment_text(words, start, end)
                wav_rel = str((seg_dir / f"seg_{j:03d}.wav").relative_to(args.root))
                sf.write(args.root / wav_rel, wav[int(start * sr) : int(end * sr)], sr)
                rows_out.write(
                    json.dumps(
                        {
                            "seg_id": seg_id,
                            "set": split,
                            "call_id": rid,
                            "role": "client",
                            "wav": wav_rel,
                            "start": start,
                            "end": end,
                            "duration": round(end - start, 3),
                            "text": text,
                            "n_words": n_words,
                            "vad_params": VAD_PARAMS,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n_total += 1
            rows_out.flush()
            if i % 500 == 0:
                print(f"{i}/{len(todo)} записей, сегментов: {n_total}", flush=True)
    print(f"готово: {n_total} сегментов -> {segments_path}")


if __name__ == "__main__":
    main()
