# Датасет DUSHa: запись фиксации

Разметка завершена: без метки 1 из 170360 — невозобновляемые отказы (дегенерация ответа разметчика, исчерпаны ретраи).

Сгенерировано `2026-11-15 11:47 UTC` скриптом `scripts/dusha_freeze.py` на коммите `589ba6b09a9a7e62eb5b46d3a50f17e218542c86`, рабочее дерево кода чистое.

Метки end-of-turn выставлены LLM и детерминированно не воспроизводятся.
`manifest.jsonl` — полный пул размеченных сниппетов (~91,5 ч речи);
датасет v1 для тренировки — 10-часовое подмножество `manifest_10h.jsonl`
(протокол отбора — в `report_10h.json`); хеши ниже.
Восстановление остального вывода конвейера воспроизводимо по цепочке версий.

## Источник

- HF-зеркало `xbgoose/dusha` (аудио+эмоции DUSHa, 16 кГц), ревизия `e3e309de7723f4dc4a0230b4b9d725061d561044`.
- Русских диалогов в датасете нет: acted-реплики с эмоциями; роль в сниппетах одна — client.
- Сплит: HF `train` → train, HF `test` → val (пересечения дикторов между сплитами DUSHa нет).

## Цепочка воспроизведения

- Код пайплайна: коммит `589ba6b09a9a7e62eb5b46d3a50f17e218542c86` (ветка dusha-eot).
- Извлечение и ресемплинг: `uv run scripts/dusha_extract.py`.
- ASR: `uv run scripts/dusha_transcribe.py` через GigaAM (`POST localhost:8080/spt?words=true`, внешний сервис ASR на внутренней GPU-машине, версия = его веса на момент прогонов 2026-11-14/15).
- VAD: `uv run scripts/dusha_cut.py`, silero-vad==6.2.3, prob 0.5, min_silence 200 мс, min_speech 250 мс, pad 30 мс, max 15 с.
- Разметка: `uv run scripts/dusha_label.py`, модель `Qwen3.8-Flash-Next-FP8` (OpenAI-совместимый LLM-прокси организации, адрес — из CLOSECHAT_BASE_URL), temperature=0. Первые ~1,4 тыс. сниппетов — с размышлениями модели (max_tokens=8000), остальные — с `enable_thinking=false`; контроль согласия меток на 1248 сниппетах: 93,2%. Из этих же меток `scripts/train_dusha.py --label-scheme` строит 3-классовую (wait→incomplete), бинарную complete-vs-rest и 4-классовую схемы головы.
- SYSTEM_PROMPT sha256: `bf860101c6d26e2b4b59be0158cd02173dd2f1d087786d72116c9fd19d1c23c3`.
- Окружение: python 3.12.3, torch 2.15.0, uv.lock sha256 `64764a74284bc1a1…`.

## Артефакты (sha256)

| файл | sha256 |
|---|---|
| `data/dusha/vad_segments/segments.jsonl` | `f21100b0b9689eed6cc10bef32f453bca2a5dea4126532c60dbf59d05557276a` |
| `data/dusha/snippets_all.jsonl` | `21b088c9e9279666f788814d2bd8d17bd75dc4e824a3c8638c5bedf886699bc0` |
| `data/dusha/labels_all.jsonl` | `4ea13db70cf3fb0a4cfb5785650ef1ad00f05b0b225779c9f50bcfa45639fba9` |
| `data/dusha/manifest.jsonl` | `33218b8083b3c87254937225a4e095145896372c3999ac0980cf5811afb56fe5` |
| `data/dusha/report.json` | `6c57d3d1b7665cf5743ff96347cab8af90136fed1a9c77d9505e5ae41eac4a2c` |
| `data/dusha/manifest_10h.jsonl` | `8f3601ecca827da4aefce4df4c2feb893b534ff7a35c94bf07cb8be7fdb88504` |
| `data/dusha/report_10h.json` | `77a69123511fbb4c9818f82aa0e535c0b58ffb4331693e9e50f29ddf2f61de5d` |

Волны: `wav16k/` — 164387 записей, `vad_segments/` — 174090 сегментов (детерминированы source+код+параметры VAD; индекс — segments.jsonl выше).

## Состав (report.json)

```json
{
  "total": 170359,
  "classes": {
    "complete": 136294,
    "incomplete": 24730,
    "backchannel": 9092,
    "wait": 243
  },
  "wait_share": 0.0014263995444913388,
  "confidence_mean": 0.9386393439736087,
  "confidence_lt_070": 2039,
  "recordings": 161648,
  "recordings_train": 147879,
  "per_split": {
    "train": {
      "complete": 124696,
      "incomplete": 22591,
      "backchannel": 8371,
      "wait": 228
    },
    "val": {
      "complete": 11598,
      "incomplete": 2139,
      "backchannel": 721,
      "wait": 15
    }
  },
  "snippets_wo_label": 1
}
```

## Замечание о фиксации

Хеши выше — контрольные для последующих прогонов: любое изменение манифеста или меток после этой записи означает новую версию датасета и требует перефиксации и перевалидации результатов в `docs/eval_dusha.md`.
