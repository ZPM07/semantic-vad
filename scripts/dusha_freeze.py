"""Фиксация состава датасета DUSHa: генерация docs/research/dataset_dusha.md.

Метки LLM-разметки детерминированно не воспроизводятся, поэтому фиксируются
хеши артефактов и полная цепочка версий (HF-ревизия источника, коммит кода,
параметры VAD, модель и промпт разметки). Перезапускаемо: перегенерирует
документ по текущему состоянию data/dusha.

Запуск: uv run scripts/dusha_freeze.py
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from semantic_vad.dusha import SYSTEM_PROMPT
from semantic_vad.paths import DOCS_DIR, DUSHA_DIR, DUSHA_RAW_DIR, PROJECT_ROOT

ARTIFACTS = (
    "vad_segments/segments.jsonl",
    "snippets_all.jsonl",
    "labels_all.jsonl",
    "manifest.jsonl",
    "report.json",
)
# датасет v1 для тренировки — 10-часовое подмножество (scripts/dusha_subset.py)
SUBSET_ARTIFACTS = ("manifest_10h.jsonl", "report_10h.json")
CODE_PATHS = ("src", "scripts", "tests", "pyproject.toml", "uv.lock")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*cmd: str) -> str:
    return subprocess.run(
        ("git", *cmd),
        capture_output=True,
        text=True,
        check=True,
        cwd=PROJECT_ROOT,
    ).stdout.strip()


def hf_revision() -> str:
    """Ревизия HF-зеркала из кэша локальной закачки (имя файла trees/<sha>.json)."""
    trees = sorted((DUSHA_RAW_DIR / ".cache/huggingface/trees").glob("*.json"))
    return (
        trees[0].stem
        if len(trees) == 1
        else f"НЕ ОДНА ЗНАЧЕНА: {[t.stem for t in trees]}"
    )


def count_files(pattern: str, root: Path) -> int:
    return sum(1 for _ in root.glob(pattern))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DUSHA_DIR)
    parser.add_argument("--out", type=Path, default=DOCS_DIR / "dataset_dusha.md")
    parser.add_argument(
        "--final",
        action="store_true",
        help="неполная разметка — осознанная: вместо черновика печатается примечание",
    )
    args = parser.parse_args()

    # скрипт лежит в scripts/ (он в sys.path при запуске по пути) — модель берём оттуда
    from dusha_label import DEFAULT_MODEL

    from_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    head = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--", *CODE_PATHS)
    report = json.loads((args.root / "report.json").read_text(encoding="utf-8"))

    lines = [
        "# Датасет DUSHa: запись фиксации",
        "",
    ]
    wo = report.get("snippets_wo_label")
    if wo and not args.final:
        lines += [
            f"**ЧЕРНОВИК: не все сниппеты размечены (без метки: "
            f"{wo}). Итоговая фиксация — после завершения разметки.**",
            "",
        ]
    elif wo:
        lines += [
            f"Разметка завершена: без метки {wo} из {report['total'] + wo} — невозобновляемые "
            "отказы (дегенерация ответа разметчика, исчерпаны ретраи).",
            "",
        ]
    lines += [
        f"Сгенерировано `{from_ts}` скриптом `scripts/dusha_freeze.py` "
        f"на коммите `{head}`"
        + (", рабочее дерево ИЗМЕНЕНО." if dirty else ", рабочее дерево кода чистое."),
        "",
        "Метки end-of-turn выставлены LLM и детерминированно не воспроизводятся.",
        "`manifest.jsonl` — полный пул размеченных сниппетов (~91,5 ч речи);",
        "датасет v1 для тренировки — 10-часовое подмножество `manifest_10h.jsonl`",
        "(протокол отбора — в `report_10h.json`); хеши ниже.",
        "Восстановление остального вывода конвейера воспроизводимо по цепочке версий.",
        "",
        "## Источник",
        "",
        f"- HF-зеркало `xbgoose/dusha` (аудио+эмоции DUSHa, 16 кГц), ревизия `{hf_revision()}`.",
        "- Русских диалогов в датасете нет: acted-реплики с эмоциями; роль в сниппетах одна — client.",
        "- Сплит: HF `train` → train, HF `test` → val (пересечения дикторов между сплитами DUSHa нет).",
        "",
        "## Цепочка воспроизведения",
        "",
        f"- Код пайплайна: коммит `{head}` (ветка dusha-eot).",
        "- Извлечение и ресемплинг: `uv run scripts/dusha_extract.py`.",
        "- ASR: `uv run scripts/dusha_transcribe.py` через GigaAM (`POST localhost:8080/spt?words=true`, "
        "внешний сервис ASR на внутренней GPU-машине, версия = его веса на момент прогонов 2026-11-14/15).",
        f"- VAD: `uv run scripts/dusha_cut.py`, silero-vad=={metadata.version('silero-vad')}, "
        "prob 0.5, min_silence 200 мс, min_speech 250 мс, pad 30 мс, max 15 с.",
        f"- Разметка: `uv run scripts/dusha_label.py`, модель `{DEFAULT_MODEL}` "
        "(OpenAI-совместимый LLM-прокси организации, адрес — из CLOSECHAT_BASE_URL), "
        "temperature=0. Первые ~1,4 тыс. сниппетов — с размышлениями "
        "модели (max_tokens=8000), остальные — с `enable_thinking=false`; контроль "
        "согласия меток на 1248 сниппетах: 93,2%. Из этих же меток "
        "`scripts/train_dusha.py --label-scheme` строит 3-классовую (wait→incomplete), "
        "бинарную complete-vs-rest и 4-классовую схемы головы.",
        f"- SYSTEM_PROMPT sha256: `{hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()}`.",
        f"- Окружение: python {sys.version.split()[0]}, torch {metadata.version('torch')}, "
        f"uv.lock sha256 `{sha256_file(PROJECT_ROOT / 'uv.lock')[:16]}…`.",
        "",
        "## Артефакты (sha256)",
        "",
        "| файл | sha256 |",
        "|---|---|",
    ]
    for name in ARTIFACTS:
        p = args.root / name
        digest = sha256_file(p) if p.is_file() else "ОТСУТСТВУЕТ"
        lines.append(f"| `data/dusha/{name}` | `{digest}` |")
    for name in SUBSET_ARTIFACTS:
        p = args.root / name
        digest = sha256_file(p) if p.is_file() else "не собран (dusha_subset.py)"
        lines.append(f"| `data/dusha/{name}` | `{digest}` |")
    n_wav = count_files("wav16k/*/*.wav", args.root)
    n_seg_wav = count_files("vad_segments/*/*/*/*.wav", args.root)
    lines += [
        "",
        f"Волны: `wav16k/` — {n_wav} записей, `vad_segments/` — {n_seg_wav} сегментов "
        "(детерминированы source+код+параметры VAD; индекс — segments.jsonl выше).",
        "",
        "## Состав (report.json)",
        "",
        "```json",
        json.dumps(report, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Замечание о фиксации",
        "",
        "Хеши выше — контрольные для последующих прогонов: любое изменение манифеста "
        "или меток после этой записи означает новую версию датасета и требует "
        "перефиксации и перевалидации результатов в `docs/research/eval_dusha.md`.",
        "",
    ]
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"зафиксировано: {args.out}")


if __name__ == "__main__":
    main()
