"""Восстановить WAV по таймкодам манифеста команды без повторного ASR и разметки."""

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from domain_prepare import SAMPLE_RATE, datahive_calls, to_wav16k

from semantic_vad.paths import DOMAIN_DEMO_DIR


def infobay_channels(parquet, tmp):
    """Имена звонков берём из ClassLabel, каналы из имён WAV, порядок строк произволен."""
    table = pq.read_table(parquet)
    meta = json.loads(table.schema.metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
    result = {}
    for i, row in enumerate(table.to_pylist()):
        call = "ib_" + names[row["label"]].replace(" ", "_")
        audio = row["audio"]
        role = {"SPEAKER_00.wav": "spk0", "SPEAKER_01.wav": "spk1"}[
            Path(audio["path"]).name
        ]
        if (call, role) in result:
            raise ValueError(f"повтор дорожки {call} {role}")
        wav = tmp / f"track_{i}.wav"
        wav.write_bytes(audio["bytes"])
        result[call, role] = (wav, 0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infobay-parquet", type=Path, required=True)
    args = parser.parse_args()
    channels = defaultdict(list)
    with (DOMAIN_DEMO_DIR / "manifest.jsonl").open(encoding="utf-8") as manifest:
        for line in manifest:
            row = json.loads(line)
            channels[row["call_id"], row["role"]].append(row)
    files = {
        (call["call_id"], f"spk{i}"): (Path(call["path"]), i)
        for call in datahive_calls()
        for i in (0, 1)
    }
    with tempfile.TemporaryDirectory() as tmp:
        files.update(infobay_channels(args.infobay_parquet, Path(tmp)))
        if missing := channels.keys() - files.keys():
            raise ValueError(f"нет исходных дорожек {sorted(missing)}")
        mono = Path(tmp) / "channel.wav"
        for (call, role), rows in channels.items():
            src, index = files[call, role]
            to_wav16k(src, role, mono, index)
            with sf.SoundFile(mono) as audio:
                for row in rows:
                    start, end = (round(row[k] * SAMPLE_RATE) for k in ("start", "end"))
                    dest = (DOMAIN_DEMO_DIR / row["wav"]).resolve()
                    if not dest.is_relative_to(DOMAIN_DEMO_DIR / "vad_segments"):
                        raise ValueError(f"неожиданный путь сегмента {dest}")
                    if not 0 <= start < end <= len(audio):
                        raise ValueError(f"неверные границы {row['seg_id']}")
                    audio.seek(start)
                    samples = audio.read(end - start, dtype="int16")
                    if dest.exists():
                        old, rate = sf.read(dest, dtype="int16")
                        if (
                            rate != SAMPLE_RATE
                            or old.shape != samples.shape
                            or (old != samples).any()
                        ):
                            raise ValueError(f"уже есть другой файл {dest}")
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(dest, samples, SAMPLE_RATE)
    print("Сегментов телефонии:", sum(map(len, channels.values())))


if __name__ == "__main__":
    main()
