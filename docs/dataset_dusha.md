# Датасет DUSHa: запись фиксации

**ЧЕРНОВИК: не все сниппеты размечены (без метки: 5891). Итоговая фиксация — после завершения разметки.**

Сгенерировано `2026-11-14 15:45 UTC` скриптом `scripts/dusha_freeze.py` на коммите `e2992b4124675b9ad4df3ea16dba3587e5246215`, рабочее дерево ИЗМЕНЕНО.

Метки end-of-turn выставлены LLM и детерминированно не воспроизводятся.
Датасетом для обучения считается `data/dusha/manifest.jsonl` с хешем ниже;
восстановление остального вывода конвейера воспроизводимо по цепочке версий.

## Источник

- HF-зеркало `xbgoose/dusha` (аудио+эмоции DUSHa, 16 кГц), ревизия `e3e309de7723f4dc4a0230b4b9d725061d561044`.
- Русских диалогов в датасете нет: acted-реплики с эмоциями; роль в сниппетах одна — client.
- Сплит: HF `train` → train, HF `test` → val (пересечения дикторов между сплитами DUSHa нет).

## Цепочка воспроизведения

- Код пайплайна: коммит `e2992b4124675b9ad4df3ea16dba3587e5246215` (ветка dusha-eot).
- Извлечение и ресемплинг: `uv run scripts/dusha_extract.py`.
- ASR: `uv run scripts/dusha_transcribe.py` через GigaAM (`POST localhost:8080/spt?words=true`, внешний сервис на ml-dev3, версия = его веса на момент прогонов 2026-11-14/15).
- VAD: `uv run scripts/dusha_cut.py`, silero-vad==6.2.3, prob 0.5, min_silence 200 мс, min_speech 250 мс, pad 30 мс, max 15 с.
- Разметка: `uv run scripts/dusha_label.py`, модель `Qwen3.8-Flash-Next-FP8` (https://closechat.kadnk.ru/api/v1), temperature=0, max_tokens=8000.
- SYSTEM_PROMPT sha256: `bf860101c6d26e2b4b59be0158cd02173dd2f1d087786d72116c9fd19d1c23c3`.
- Окружение: python 3.12.3, torch 2.15.0, uv.lock sha256 `64764a74284bc1a1…`.

## Артефакты (sha256)

| файл | sha256 |
|---|---|
| `data/dusha/vad_segments/segments.jsonl` | `4c98a4295ab14d1f9e739021a63cd0e64be5b70c0cc7063ada1c8792289c2b90` |
| `data/dusha/snippets_all.jsonl` | `672842196ec8d18a7cc131b9b13f6c0ac3d8b0e4b8d5badd5acfc7f6e7c72a33` |
| `data/dusha/labels_all.jsonl` | `0bfedd44051b8b78f171b8770d786a6119eef309a76a958e7ab730a6455aa9e7` |
| `data/dusha/manifest.jsonl` | `f466e2f825c71fe255c7c44d052006461798c01e81da30165c4a76a45b9bd989` |
| `data/dusha/report.json` | `c57dc34f0454bc9478d0b248981717e1f2c21eec60cf18b4ccfceaefc36d24fb` |

Волны: `wav16k/` — 58872 записей, `vad_segments/` — 58227 сегментов (детерминированы source+код+параметры VAD; индекс — segments.jsonl выше).

## Состав (report.json)

```json
{
  "total": 313,
  "classes": {
    "complete": 266,
    "incomplete": 44,
    "backchannel": 3
  },
  "wait_share": 0.0,
  "confidence_mean": 0.7595527156549521,
  "confidence_lt_070": 97,
  "recordings": 299,
  "recordings_train": 270,
  "per_split": {
    "train": {
      "complete": 238,
      "incomplete": 43,
      "backchannel": 3,
      "wait": 0
    },
    "val": {
      "complete": 28,
      "incomplete": 1,
      "backchannel": 0,
      "wait": 0
    }
  },
  "snippets_wo_label": 5891
}
```

## Замечание о фиксации

Хеши выше — контрольные для последующих прогонов: любое изменение манифеста или меток после этой записи означает новую версию датасета и требует перефиксации и перевалидации результатов в `docs/eval_dusha.md`.
