"""Локальная расшифровка rus-подвыборки Smart Turn исходной GigaAM v3 (CTC или RNNT).

Запуск: uv run python scripts/transcribe_gigaam.py {train,test} [--asr rnnt] [--shard i/n]
Пишет transcripts_gigaam.jsonl (RNNT: transcripts_gigaam_rnnt.jsonl) рядом с входными parquet: {id, text}.
Возобновляемый: уже расшифрованные id пропускаются. Метки и поля филлеров в файл
не попадают — текстовая модель не должна их видеть.
"""

import argparse
import json
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from semantic_vad import data
from semantic_vad.gigaam_classifier import EotClassifier, encode_frames, load_backbone
from semantic_vad.paths import (
    GIGAAM_WEIGHTS_DIR,
    SMART_TURN_TEST_RUS_DIR,
    SMART_TURN_TRAIN_RUS_DIR,
)

DIRS = {"train": SMART_TURN_TRAIN_RUS_DIR, "test": SMART_TURN_TEST_RUS_DIR}


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=DIRS)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--asr", choices=("ctc", "rnnt"), default="ctc")
    ap.add_argument(
        "--shard",
        default="0/1",
        help="i/n: часть i из n для параллельного запуска; пишет *.shard<i>.jsonl",
    )
    args = ap.parse_args()
    shard, shards = map(int, args.shard.split("/"))

    suffix = "" if args.asr == "ctc" else f"_{args.asr}"
    out = DIRS[args.split] / f"transcripts_gigaam{suffix}.jsonl"
    files = [out]
    if shards > 1:
        out = out.with_suffix(f".shard{shard}.jsonl")
        files.append(out)
    done = set()
    for path in files:
        if path.exists():
            lines = path.read_text("utf-8").splitlines()
            done |= {json.loads(line)["id"] for line in lines}
    everything = sorted(data.load_rus_split(DIRS[args.split]), key=lambda r: r.id)
    rows = [r for r in everything[shard::shards] if r.id not in done]
    rows.sort(key=lambda r: len(r.audio))  # близкие длины в батче — меньше паддинга
    print(f"уже готово: {len(done)}, осталось: {len(rows)}", flush=True)
    if not rows:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_backbone(GIGAAM_WEIGHTS_DIR / args.asr, device=device)
    clf = EotClassifier(model, freeze_backbone=True).to(device).eval()

    start = time.time()
    with out.open("a", encoding="utf-8") as f:
        for i in range(0, len(rows), args.batch):
            chunk = rows[i : i + args.batch]
            wavs = [torch.from_numpy(data.decode_wav(r.audio)) for r in chunk]
            lengths = torch.tensor([w.numel() for w in wavs], device=device)
            batch = pad_sequence(wavs, batch_first=True).to(device)
            enc, enc_len = encode_frames(clf, batch, lengths)
            texts = model.decoding.decode(model.head, enc.transpose(1, 2), enc_len)
            for row, text in zip(chunk, texts, strict=True):
                f.write(json.dumps({"id": row.id, "text": text}, ensure_ascii=False))
                f.write("\n")
    spent = time.time() - start
    print(f"ГОТОВО: {len(rows)} клипов за {spent:.0f} с -> {out}")


if __name__ == "__main__":
    main()
