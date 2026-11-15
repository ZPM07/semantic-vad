#!/usr/bin/env python3
"""Пакет для человеческой аудиторской проверки меток end-of-turn из манифеста.

Берёт строки манифеста с нужным split, делает stratified-выборку и пишет в
--out-dir: clips/ (копии волн), audit.csv (пустая колонка human_label для
заполнения) и автономную audit.html для разметки в браузере без сети.

Запуск: uv run scripts/audit_pack.py --manifest PATH --root PATH
        [--out-dir DIR] [--per-class 40] [--seed 42] [--split val]
"""

import argparse
import csv
import html
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from semantic_vad import paths
from semantic_vad.audit import (
    AUDIT_CSV_COLUMNS,
    audit_csv_rows,
    stratified_audit_sample,
)

LABELS = ("complete", "incomplete", "backchannel", "wait")
SAFE_SEG_ID = re.compile(r"[A-Za-z0-9_.-]+")
MAX_AFTER_HINTS = 3


def load_manifest_rows(path: Path, split: str) -> list[dict]:
    """Строки манифеста JSONL с заданным split."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("split") == split:
                    rows.append(row)
    return rows


def safe_clip_name(seg_id: str) -> str:
    """Имя файла волны для seg_id; seg_id ограничен безопасным алфавитом."""
    if not SAFE_SEG_ID.fullmatch(seg_id):
        raise ValueError(f"seg_id содержит недопустимые символы: {seg_id!r}")
    return f"{seg_id}.wav"


def copy_clips(rows: list[dict], root: Path, out_dir: Path) -> Path:
    """Копирует волны выбранных строк в out_dir/clips, возвращает каталог clips."""
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        src = root / row["wav"]
        if not src.is_file():
            raise FileNotFoundError(f"нет файла волны для {row['seg_id']}: {src}")
        shutil.copyfile(src, clips_dir / safe_clip_name(row["seg_id"]))
    return clips_dir


def write_csv(rows: list[dict], out_dir: Path) -> Path:
    """Пишет audit.csv с пустой колонкой human_label."""
    csv_path = out_dir / "audit.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(audit_csv_rows(rows))
    return csv_path


def after_hint_html(after: list[str]) -> str:
    items = "".join(f"<li>{html.escape(text)}</li>" for text in after[:MAX_AFTER_HINTS])
    return (
        '<aside class="hint"><p>Подсказка разметчика — не смотреть при разметке:</p>'
        f"<ul>{items}</ul></aside>"
        if items
        else ""
    )


def card_html(row: dict) -> str:
    """Карточка разметки одной строки манифеста."""
    seg_id = row["seg_id"]
    radios = "".join(
        f'<input type="radio" id="{seg_id}__{label}" name="{seg_id}" value="{label}">'
        f'<label for="{seg_id}__{label}">{label}</label>'
        for label in LABELS
    )
    attributes = " ".join(
        f'data-{name}="{html.escape(str(row.get(key, "")), quote=True)}"'
        for name, key in (
            ("seg-id", "seg_id"),
            ("wav", "wav"),
            ("source", "source"),
            ("label", "label"),
            ("confidence", "confidence"),
        )
    )
    return f"""<article class="card" {attributes}>
<h2>{html.escape(seg_id)}</h2>
<audio controls src="clips/{html.escape(safe_clip_name(seg_id))}"></audio>
<p>Метка LLM: <strong>{html.escape(str(row.get("label", "")))}</strong>
· уверенность: {html.escape(str(row.get("confidence", "")))}</p>
<p>Целевая реплика: {html.escape(str(row.get("target", "")))}</p>
{after_hint_html(list(row.get("after") or []))}
<fieldset>
<legend>Ваша метка</legend>
{radios}
</fieldset>
</article>"""


PAGE_STYLE = """
body { font-family: system-ui, sans-serif; max-width: 52rem; margin: 1rem auto;
       padding: 0 1rem; line-height: 1.4; }
.toolbar { display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; }
.card { border: 1px solid #bbb; border-radius: 8px; padding: 1rem;
        margin-block: 1rem; }
.card h2 { font-size: 1rem; margin-block: 0 0.5rem; font-family: monospace; }
.hint { color: #755f00; background: #fff8dd; padding: 0.5rem; border-radius: 6px; }
fieldset { border: 1px solid #888; border-radius: 6px; }
legend { font-weight: 600; }
label { margin-inline-end: 1rem; }
audio { width: 100%; }
"""

PAGE_SCRIPT = """
(function () {
  "use strict";
  const header = document.getElementById("app").dataset.header;
  const cards = Array.from(document.querySelectorAll("article[data-seg-id]"));
  const progress = document.getElementById("progress");

  function markedCount() {
    return cards.filter((card) => card.querySelector("input:checked")).length;
  }
  function updateProgress() {
    progress.textContent = "Отмечено " + markedCount() + " из " + cards.length;
  }
  cards.forEach((card) => {
    const saved = localStorage.getItem(card.dataset.segId);
    if (saved) {
      const input = Array.from(card.querySelectorAll("input")).find(
        (i) => i.value === saved);
      if (input) input.checked = true;
    }
  });
  document.querySelectorAll('input[type="radio"]').forEach((input) => {
    input.addEventListener("change", () => {
      localStorage.setItem(input.name, input.value);
      updateProgress();
    });
  });
  function csvField(value) {
    const text = String(value === undefined || value === null ? "" : value);
    return /[",\\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
  }
  document.getElementById("download").addEventListener("click", () => {
    const lines = [header];
    cards.forEach((card) => {
      const choice = card.querySelector("input:checked");
      lines.push([
        card.dataset.segId, card.dataset.wav, card.dataset.source,
        card.dataset.label, card.dataset.confidence,
        choice ? choice.value : "",
      ].map(csvField).join(","));
    });
    const blob = new Blob(["\\ufeff" + lines.join("\\r\\n")],
      { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "audit_marked.csv";
    link.click();
    URL.revokeObjectURL(link.href);
  });
  updateProgress();
})();
"""


def page_html(rows: list[dict]) -> str:
    """Автономная страница разметки: без внешних ресурсов и сети."""
    header = html.escape(",".join(AUDIT_CSV_COLUMNS), quote=True)
    cards = "\n".join(card_html(row) for row in rows)
    return f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Аудит меток end-of-turn</title>
<style>{PAGE_STYLE}</style>
</head>
<body>
<header>
<h1>Аудит меток end-of-turn</h1>
<p>Прослушайте аудио целевой реплики и выберите её класс. Метка LLM и текстовые
подсказки даны только для контекста — при разметке ориентируйтесь на аудио.</p>
<div class="toolbar">
<span id="progress" aria-live="polite">Отмечено 0 из {len(rows)}</span>
<button type="button" id="download">Скачать CSV</button>
</div>
<p>Ответы сохраняются в этом браузере — разметку можно продолжить после
перезагрузки страницы.</p>
</header>
<main id="app" data-header="{header}">
{cards}
</main>
<script>{PAGE_SCRIPT}</script>
</body>
</html>
"""


def write_html(rows: list[dict], out_dir: Path) -> Path:
    """Пишет audit.html со всеми карточками разметки."""
    html_path = out_dir / "audit.html"
    html_path.write_text(page_html(rows), encoding="utf-8")
    return html_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=paths.DATA_DIR / "audit_pack")
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="val")
    args = parser.parse_args()

    rows = load_manifest_rows(args.manifest, args.split)
    if not rows:
        raise ValueError(f"в манифесте {args.manifest} нет строк split={args.split}")
    sample = stratified_audit_sample(rows, args.per_class, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    copy_clips(sample, args.root, args.out_dir)
    write_csv(sample, args.out_dir)
    write_html(sample, args.out_dir)

    counts = Counter(row["label"] for row in sample)
    available = Counter(row["label"] for row in rows)
    print(f"Строк в split={args.split}: {len(rows)}, в выборке: {len(sample)}")
    for label in sorted(available):
        print(f"  {label}: {counts[label]} из {available[label]}")
    print(f"Пакет: {args.out_dir} (audit.html, audit.csv, clips/)")


if __name__ == "__main__":
    main()
