# Semantic VAD: семантический детектор конца реплики для русской телефонии

Учебный исследовательский проект: замена «акустический VAD + порог тишины» моделью,
которая по аудио решает, закончил ли говорящий мысль. Задача — русская телефония
8 кГц; 4 класса: `complete` / `incomplete` / `backchannel` / `wait`.

Полный отчёт: [`report.pdf`](report.pdf). Курсовой отчёт: [rus](docs/report/rus/main.pdf),
[eng](docs/report/eng/main.pdf) (исходники — `main.tex` рядом). Карта экспериментов:
[`docs/experiments.md`](docs/experiments.md); детальные отчёты —
[`docs/eval_binary_rus.md`](docs/eval_binary_rus.md) (трек 1) и
[`docs/eval_dusha.md`](docs/eval_dusha.md) (трек 2),
[`docs/report_text_hybrid.md`](docs/report_text_hybrid.md) (текст и гибрид).

## Результаты (кратко)

**Трек 1 — бенчмарк Smart Turn v3.2, русская подвыборка (есть previous art).**
В нативном протоколе бенчмарка (окно последних 8 с, порог 0,5) схема
«GigaAM v3 CTC + LoRA r16» (2-классовая CE-голова, CTC-ветвь выключена —
транскриптов в бенчмарке нет)
даёт accuracy 0,9625 / F1 0,9648 / ROC AUC 0,9885 против опубликованного
best-for-rus 0,9441 / 0,947 (числа — таблица бенчмарков карточки модели
`pipecat-ai/smart-turn-v3`; наш прокат модели — 0,9441, таблицы воспроизведены).
Спаренный бутстреп: Δacc +1,86 п.п. [+0,75; +3,00], ΔROC AUC +1,13
[+0,50; +1,84] (ΔF1 — +1,73 п.п. точечно) — ДИ исключают ноль. Это превышение опубликованного результата на
датасете с previous art.

**Трек 2 — наша разметка (DUSHa 10 ч + живая телефония 2,3 ч речи, 23 звонка).**
Бинарная задача complete-vs-rest в формате бенчмарка. Наша аудио-модель значимо
сильнее zero-shot Smart Turn v3.2 (протокол полного аудио): на val DUSHa
Δacc +26,5 п.п. [+23,5; +29,6], ΔAUC +25,5 [+22,5; +28,6]; на живой телефонии
через доменный мост Δacc +28,1 [+22,1; +34,1], ΔAUC +10,1 [+4,5; +15,8]. Базлайн тишины (продакшн-порог 0,3 с) —
на уровне случайного (AUC 0,52–0,53): задача действительно семантическая.
Оговорки: метки поставлены LLM и человеком не проверены; текстовый каскад
ASR→LLM сильнее аудио, но это завышенная верхняя граница (разметчик и каскад —
одна модель, метки построены по будущему).

**Текст и гибрид «аудио + текст» (все три датасета).** К готовым аудиомоделям
добавляли небольшие текстовые (TF-IDF, `rubert-tiny2`, `rubert-base`). Разность
«гибрид − аудио» с `rubert-tiny2`, ROC AUC, п.п.: Smart Turn +0,02 [−0,02; +0,06];
DUSHa +7,6 [+6,2; +9,1]; телефония +5,0 [+1,5; +8,2]. На двух последних метки
ставила LLM по тексту, что даёт текстовой модели фору. По независимой от LLM метке
(кто заговорил следующим) гибрид на телефонии хуже аудио: −5,1 [−8,7; −1,3].
Поэтому польза текста не подтверждена, основной остаётся аудиомодель. Отчёт:
[`docs/report_text_hybrid.md`](docs/report_text_hybrid.md), там же команды для
повтора.

## Подход

Основная линия — дообучение **GigaAM v3 CTC** (акустический backbone, независим
от ошибок ASR): замороженный энкодер + LoRA r16 α32 во всех Linear энкодера +
MLP-голова, лосс CE + 0.3·CTC (вспомогательная распознавательная ветка; на
бенчмарке CTC-ветвь выключена — транскриптов нет, а в контрольном прогоне Б
вместо CE-головы бинарный BCE-логит), best epoch по val macro-F1,
seed 42. Схема доклада К. Бородина. Recipe: претрейн на
DUSHa → доменный мост на живых звонках.

Конкуренты и базлайны: Smart Turn v3.2 (zero-shot), линейная проба, базлайн
тишины (silero-vad + порог), тривиальный, текстовый каскад ASR→LLM.

## Данные и лицензии

| датасет | что это | объём | лицензия |
|---|---|---|---|
| Smart Turn v3.2 rus (`pipecat-ai/smart-turn-data-v3.2-*`) | бенчмарк end-of-turn, русская подвыборка (100 % TTS-синтетика) | 12 966 train / 1 468 test | CC BY 4.0 |
| DUSHa (`xbgoose/dusha`) | acted-диалоги 16 кГц; наша LLM-разметка end-of-turn | 170 359 меток, обучающее подмножество 10 ч | открытая (HF-зеркало) |
| DataHive ru sample, InfoBayAI sample | живые VoIP/телефонные звонки 8 кГц, доменный мост | 2,3 ч речи, 23 звонка | демо-записи вендоров; лицензия на перераспространение не заявлена |

Русского публичного бенчмарка end-of-turn с человеческой разметкой не
существует — наша разметка телефонных данных сама по себе вклад. Фиксация
датасетов с хешами: [`docs/dataset_dusha.md`](docs/dataset_dusha.md),
[`docs/dataset_domain_demo.md`](docs/dataset_domain_demo.md),
[`docs/release_manifest.md`](docs/release_manifest.md).

## Окружение и запуск

Python ≥ 3.12, менеджер — uv.

```bash
uv sync
uv run python scripts/download_data.py test       # rus-подвыборки бенчмарка
uv run python scripts/download_data.py train
uv run python scripts/download_weights.py smart-turn
uv run python scripts/download_weights.py gigaam-ctc

# трек 1 (прогон Б, контрольный): аудит+сплиты → базлайн ONNX → LoRA
uv run python scripts/prepare_splits.py           # аудит + сплиты (seed 42)
uv run python scripts/eval_smart_turn.py          # базлайн ONNX
uv run python scripts/train_gigaam.py --mode lora # LoRA, 1× RTX 4090 ~10 мин;
                                                  # метрики пишет сам в eval_results

# трек 1 (прогон А, заголовочный): crc32-сплит, бинарная голова без CTC-ветви
uv run python scripts/smart_turn_prepare.py
uv run python scripts/train_dusha.py \
  --manifest data/smart_turn_rus_train/manifest.jsonl --root data/smart_turn_rus_train \
  --label-scheme complete_vs_rest --ctc-weight 0 \
  --out-dir weights/gigaam_smart_turn_lora_best

# заголовочные метрики в нативном протоколе бенчмарка (окно последних 8 с):
# acc 0,9625 / F1 0,9648 / AUC 0,9885; нужен baseline_smart_turn_v3.2.json
uv run python scripts/eval_protocol_8s.py \
  --checkpoint weights/gigaam_smart_turn_lora_best/model.pt

# регрессия 3-классовых чекпойнтов на бенчмарке (нулевой перенос): размер головы
# берётся из чекпойнта; сами эти три чекпойнта — из релизного пакета
# (docs/release_manifest.md), командами выше не собираются; чекпойнты
# train_gigaam.py сюда не подаются
uv run python scripts/eval_smart_turn_rus.py \
  --checkpoint weights/gigaam_eot_dusha_lora_best/model.pt \
  --checkpoint weights/gigaam_eot_domain_lora_best/model.pt \
  --checkpoint weights/gigaam_eot_domain_lora_v2_best/model.pt

# трек 2: претрейн на DUSHa → доменный мост → сводное сравнение с бутстрепами
uv run python scripts/train_dusha.py --manifest data/dusha/manifest_10h.jsonl \
  --root data/dusha --label-scheme complete_vs_rest \
  --out-dir weights/gigaam_eot_binary_dusha_lora_best
uv run python scripts/train_dusha.py --manifest data/domain_demo/manifest.jsonl \
  --root data/domain_demo \
  --init-checkpoint weights/gigaam_eot_binary_dusha_lora_best/model.pt \
  --label-scheme complete_vs_rest --balance-classes \
  --out-dir weights/gigaam_eot_binary_domain_lora_v2_best
uv run python scripts/compare_sota_our_data.py --dataset {domain,dusha}

# текст и гибрид на DUSHa и телефонии: нужны манифесты и вероятности аудиомоделей,
# аудио не нужно; полный список команд и Smart Turn — docs/report_text_hybrid.md
uv run python scripts/download_weights.py rubert-tiny2
for d in dusha domain; do
  uv run python scripts/text_hybrid_our_data.py train --dataset $d --model tiny2 --seed 42 1 2
done

uv run --with pytest pytest tests/
```

Данные и веса в git не входят (`data/`, `weights/` в .gitignore); артефакты
оценок зафиксированы в `docs/eval_results/`; релизный манифест датасетов —
`docs/release_manifest.md` (регенерируется `scripts/release_manifest.py`).

## Структура репозитория

```
docs/            # отчёты: эксперименты, датасеты, оценки; PDF отчётов и статьи;
                 # курсовой отчёт — docs/report/{rus,eng}/
scripts/         # загрузка данных/весов, разметка, обучение, оценка, фиксация
src/semantic_vad/# пакет: модели, датасеты, базлайны, пути
                      (просодические признаки — в ветке gigaam-smartturn-prosody)
tests/           # unit-тесты загрузчиков и базлайнов
report.pdf       # итоговый отчёт по проекту
```

Код и отчёт проекта — под лицензией MIT (`LICENSE`); лицензии датасетов — в
таблице выше.

Команда разработки: Смирнов Василий (ZPM07), Вагапов Данил (adast),
Куткина Татьяна (tatyana-kutkina), Толя (Tolia-GH), Денис (tlum1)
