# AGENTS.md

## Задача проекта

Семантический детектор конца реплики (end-of-turn, «semantic VAD») для русской
телефонии 8 кГц: замена «акустический VAD + порог тишины 300 мс» на модель,
решающую по аудио, закончил ли говорящий мысль. 4 класса: `complete` /
`incomplete` / `backchannel` / `wait`.

Зафиксированные решения (не пересматривать без обсуждения):
- Основная линия — дообучение **GigaAM** (акустический backbone, независим от
  ошибок ASR): LoRA + голова на 4 класса, лосс CE + 0.3·CTC — схема доклада
  К. Бородина. Этап 2 — добавление акустики (F0/интонация, энергия, темп).
- Smart Turn v3.2 (Pipecat, ONNX, Whisper-Tiny + линейный классификатор) —
  нулевой базлайн без обучения.
- Текстовый каскад (ASR → текстовый классификатор) — только дополнительный
  базлайн, не основной путь.
- Данные — открытые датасеты и бенчмарки. Разметка — агентная.

## Структура репозитория

```
docs/            # 3 доклада PDF + статья arXiv 2609.11066 + report.html (саммари)
src/semantic_vad/# пакет; все пути проекта — в semantic_vad.paths (src/paths.py — shim)
scripts/         # утилиты: download_data.py, download_weights.py, extract_lang.py, transcribe_rus.py
tests/           # unit-тесты загрузчиков (pytest)
```

## Данные и лицензии

- Бенчмарк: `pipecat-ai/smart-turn-data-v3.2-{test,train}` (CC BY 4.0), колонки:
  `audio`, `id`, `language`, `endpoint_bool` (метка), `midfiller`, `endfiller`,
  `synthetic`, `spoken_text`, `dataset`. В работе только русская подвыборка:
  `uv run scripts/download_data.py test|train` докачивает полный parquet,
  оставляет из него строки `language == 'rus'` и удаляет полный файл
  (`--keep-full` оставляет). Докачивающий, безопасно перезапускать. Русских
  строк: test — 1468, train — 12 966 (~5% датасета).
- Транскрипция rus-подвыборки: `uv run scripts/transcribe_rus.py` (ASR
  x5-asr-large, ключ из `~/.config/opencode/opencode.json`) → `transcripts.jsonl`
  рядом с входными parquet.
- Веса: `uv run scripts/download_weights.py [smart-turn|gigaam-ctc|gigaam-rnnt]`:
  smart-turn — ONNX v3.2 cpu+gpu (BSD-2); gigaam-* — чекпойнт ревизии
  `ctc`/`rnnt` + tokenizer из `ai-sage/GigaAM-v3` (MIT). Скачивание
  идемпотентно (пропуск по размеру).
- **Политика лицензий: датасеты с лицензиями, запрещающими коммерческое
  использование, не использовать вовсе.** Новые данные — только CC BY/MIT/etc.
  после проверки. Русского публичного бенчмарка end-of-turn не существует.

## Окружение

- Python ≥3.12, менеджер — **uv** (`uv sync`, запуск скриптов — `uv run ...`,
  они импортируют `pyarrow`, он в зависимостях).
- Тесты: `uv run --with pytest pytest tests/`.

## Соглашения

- Комментарии и документация — на русском (так же, как этот файл).
- Пути — только через `semantic_vad.paths`, не хардкодить абсолютные пути.
