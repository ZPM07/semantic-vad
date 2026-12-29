#!/usr/bin/env python3
"""Манифест релиза артефактов: датасеты с разметкой и чекпойнты для S3/Google Drive.

Считает пофайловые sha256 и размеры, агрегатный хеш датасета (sha256 от
конкатенации пофайловых хешей в сортировке по пути — проверяемо скриптом),
и пишет docs/research/release_manifest.md и data/release/manifest.json. Пути S3 —
шаблон: бакет задаётся при выгрузке, структура фиксирована этим скриптом.

Запуск: uv run scripts/release_manifest.py [--skip-wav-hashes]
"""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from semantic_vad.paths import DATA_DIR, DOCS_DIR, PROJECT_ROOT, WEIGHTS_DIR

S3_PREFIX = "s3://<BUCKET>/semantic-vad/"

DATASETS = {
    "dusha_10h_v1": {
        "root": DATA_DIR / "dusha",
        "meta": ["manifest_10h.jsonl", "report_10h.json"],
        "wave_manifest": "manifest_10h.jsonl",
        "s3": "datasets/dusha_10h_v1/",
    },
    "domain_demo_v1": {
        "root": DATA_DIR / "domain_demo",
        "meta": ["manifest.jsonl", "report.json"],
        "wave_manifest": "manifest.jsonl",
        "s3": "datasets/domain_demo_v1/",
    },
}
CHECKPOINT_GLOB = "gigaam_eot_*/model.pt"
CHECKPOINT_S3 = "checkpoints/"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_entry(path: Path, root: Path, skip_hash: bool) -> dict:
    return {
        "path": str(path.relative_to(root)),
        "bytes": path.stat().st_size,
        "sha256": "" if skip_hash else sha256_file(path),
    }


def aggregate_hash(entries: list[dict]) -> str:
    """Хеш датасета: sha256 от конкатенации пофайловых sha256 (пути сортированы)."""
    h = hashlib.sha256()
    for e in sorted(entries, key=lambda e: e["path"]):
        h.update(e["sha256"].encode())
    return h.hexdigest()


def dataset_entry(name: str, spec: dict, skip_wav: bool) -> dict:
    root = spec["root"]
    entries = [file_entry(root / m, root, skip_hash=False) for m in spec["meta"]]
    waves = sorted(
        {
            json.loads(line)["wav"]
            for line in (root / spec["wave_manifest"])
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        }
    )
    missing = [w for w in waves if not (root / w).exists()]
    if missing:
        raise SystemExit(
            f"{name}: нет {len(missing)} волн из манифеста, напр. {missing[:3]}"
        )
    entries += [file_entry(root / w, root, skip_hash=skip_wav) for w in waves]
    hashes_present = all(e["sha256"] for e in entries)
    return {
        "name": name,
        "files": len(entries),
        "bytes": sum(e["bytes"] for e in entries),
        "aggregate_sha256": aggregate_hash(entries) if hashes_present else None,
        "s3": S3_PREFIX + spec["s3"],
        "entries": entries,
    }


def checkpoint_entries() -> list[dict]:
    out = []
    for model_pt in sorted(WEIGHTS_DIR.glob(CHECKPOINT_GLOB)):
        e = file_entry(model_pt, WEIGHTS_DIR, skip_hash=False)
        e["path"] = f"{model_pt.parent.name}/model.pt"
        e["s3"] = S3_PREFIX + CHECKPOINT_S3 + e["path"]
        out.append(e)
    return out


def human(mb: float) -> str:
    return f"{mb / 1024:.2f} ГБ" if mb >= 1024 else f"{mb:.0f} МБ"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-wav-hashes",
        action="store_true",
        help="не хешировать волны (быстрый прогон структуры; агрегатный хеш не считается)",
    )
    args = parser.parse_args()

    datasets = [
        dataset_entry(name, spec, args.skip_wav_hashes)
        for name, spec in DATASETS.items()
    ]
    checkpoints = checkpoint_entries()
    if not checkpoints:
        raise SystemExit("нет чекпойнтов по шаблону " + CHECKPOINT_GLOB)

    manifest = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "code_commit": subprocess_head(),
        "s3_prefix": S3_PREFIX,
        "datasets": [{k: v for k, v in d.items() if k != "entries"} for d in datasets],
        "checkpoints": checkpoints,
    }
    (DATA_DIR / "release").mkdir(parents=True, exist_ok=True)
    payload = {
        **manifest,
        "dataset_entries": {d["name"]: d["entries"] for d in datasets},
    }
    (DATA_DIR / "release" / "manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False)
    )

    lines = [
        "# Релизный манифест: датасеты и чекпойнты",
        "",
        f"Сгенерировано `{manifest['generated']}` скриптом `scripts/release_manifest.py`",
        f"на коммите `{manifest['code_commit']}`. Бакет задаётся при выгрузке, структура фиксирована.",
        "",
        "## Датасеты",
        "",
        "| датасет | файлов | размер | агрегатный sha256 (волны+метаданные) | путь в хранилище |",
        "|---|---|---|---|---|",
    ]
    for d in datasets:
        agg = d["aggregate_sha256"] or "—"
        lines.append(
            f"| {d['name']} | {d['files']} | {human(d['bytes'] / 1e6)} | `{agg[:16]}…` | `{d['s3']}` |"
        )
    lines += [
        "",
        "Агрегатный хеш: sha256 от конкатенации пофайловых sha256, упорядоченных по пути",
        "(`uv run scripts/release_manifest.py` пересчитывает; пофайловый список — в",
        "`data/release/manifest.json`).",
        "",
        "## Чекпойнты",
        "",
        "| чекпойнт | размер | sha256 | путь в хранилище |",
        "|---|---|---|---|",
    ]
    for c in checkpoints:
        lines.append(
            f"| {c['path'].removesuffix('/model.pt')} | {human(c['bytes'] / 1e6)} | `{c['sha256'][:16]}…` | `{c['s3']}` |"
        )
    lines += [
        "",
        "Базовые веса GigaAM в релиз не входят (MIT, public HF): `uv run scripts/download_weights.py gigaam-ctc`.",
        "",
    ]
    out = DOCS_DIR / "release_manifest.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    for d in datasets:
        print(f"{d['name']}: {d['files']} файлов, {human(d['bytes'] / 1e6)}")
    print(f"{len(checkpoints)} чекпойнтов; сохранено: {out}")


def subprocess_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True
    ).stdout.strip()


if __name__ == "__main__":
    main()
