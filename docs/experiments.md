# Карта экспериментов

Два основных трека, эксперименты с текстом и их артефакты. Датасеты: `docs/dataset_dusha.md`,
`docs/dataset_domain_demo.md`; хеши и размеры для выгрузки: `docs/release_manifest.md`;
полные отчёты: `docs/eval_binary_rus.md` (трек 1), `docs/eval_dusha.md` (трек 2).
[Абляции GigaAM](gigaam_ablations.md) сравнивают вклад CTC, пулинга и длины контекста на телефонии.
Код фиксации: коммит `589ba6b09a9a7e62eb5b46d3a50f17e218542c86` (ветка
dusha-eot); метки LLM невоспроизводимы детерминированно —
воспроизводятся хеши и цепочки версий.

Общая конфигурация всех прогонов GigaAM (контракт кита): backbone GigaAM v3 CTC
заморожен + LoRA r16 α32 во всех Linear энкодера + MLP-голова
(LN → 2D→256 → ReLU → Dropout 0.2 → C), лосс CE + 0.3·CTC (вспомогательная
распознавательная ветка), best epoch по val macro-F1, seed 42.

## Трек 1 — предыдущие работы (бенчмарк Smart Turn v3.2 rus, 2 класса)

Вопрос: можно ли превзойти опубликованные числа бенчмарка нашей схемой.
Данные: `pipecat-ai/smart-turn-data-v3.2-{test,train}`, русская подвыборка
(1 468 / 12 966 строк, 100 % синтетических — верхняя граница).

- данные: `scripts/smart_turn_prepare.py` (сплит `prepare_splits.py`, seed 42);
- обучение: `scripts/train_gigaam.py` (бинарная голова; полный вход,
  8 с — окно базлайна);
- оценка: `scripts/eval_smart_turn_rus.py`, `scripts/eval_checkpoint.py`;
- базлайн: `scripts/eval_smart_turn.py` (zero-shot Smart Turn v3.2).

Итог: acc 0,9625 / F1 0,9648 / AUC 0,9885 в протоколе базлайна против
опубликованного best-for-rus 0,9441 / 0,947 (AUC 0,9773 — наш прокат
GPU-модели, в опубликованной таблице AUC нет); Δacc +1,86 п.п.
[+0,75, +3,00] спаренным бутстрепом. Файлы: `data/eval_results/gigaam_smart_turn_lora*.json`,
чекпойнты `weights/gigaam_smart_turn_lora_best/`, `weights/gigaam_eot_lora_best*`.

## Трек 2 — SotA на нашей разметке (бинарная complete-vs-rest)

Вопрос: лучше ли наша аудио-модель конкурентов на русской телефонии с нашей
разметкой. Данные и метки — DUSHa 10 ч и доменные демо-звонки (карточки датасетов);
метрики — acc / F1(complete) / ROC AUC при пороге 0.5, спаренный бутстреп 2000
(детерминированный seed 42), протоколы «полное аудио» и «последние 8 с».

Обучение (схемы меток `--label-scheme`, чекпойнт хранит схему):

    uv run python scripts/train_dusha.py --manifest data/dusha/manifest_10h.jsonl \
      --root data/dusha --label-scheme {3class,complete_vs_rest,4class} ...
    # доменный шаг — то же с --init-checkpoint <dusha-чекпойнт> и манифестом демо-звонков;
    # v2 добавляет --balance-classes (взвешенная выборка)

- нулевой базлайн: zero-shot Smart Turn v3.2 (`scripts/eval_binary_our_data.py`);
- тривиальный базлайн: всегда incomplete (там же);
- базлайн тишины: `semantic_vad/baselines.py`, `scripts/compare_sota_our_data.py`
  (score = тишина после реплики; точки: продакшен-порог 0,3 с и лучший порог по train);
- текстовый каскад: `scripts/eval_text_cascade.py` (ASR-текст → та же LLM без
  будущего; круговая зависимость — разметчик и каскад одна модель, результат —
  верхняя граница);
- сводка и бутстреп: `scripts/compare_sota_our_data.py --dataset {domain,dusha}`
  → `data/eval_results/sota_binary_{domain,dusha}.json`;
- человеческая аудитория: `scripts/audit_pack.py` → пакеты `data/audit_pack_{domain,dusha}`
  (122 + 135 клипов, `audit.html` для ручной разметки офлайн).

Итог (val домена, полное аудио; подробности и ДИ — в `docs/eval_dusha.md`):
наша модель значимо лучше Smart Turn по accuracy и ROC AUC, F1 при фиксированном
пороге — нет; базлайн тишины и zero-shot Smart Turn на уровне случайного;
текстовый каскад сильнее аудио (с оговоркой круговой зависимости); 4-классовая
схема подтверждает, что слияние `wait` с `incomplete` ничего не стоит.

## Текст и гибрид «аудио + текст» (все три датасета)

Вопрос: добавляет ли текст реплики что-то к аудиомодели. Данные: Smart Turn rus, DUSHa
10 ч и доменные демо-звонки, те же сплиты, что у аудио. Модели: TF-IDF, `rubert-tiny2`,
`rubert-base`; позднее слияние с готовыми вероятностями аудио; сиды 42, 1, 2.

- отчёт и все команды: `docs/report_text_hybrid.md`;
- Smart Turn, расшифровка: `scripts/transcribe_gigaam.py`;
- Smart Turn, обучение и оценка: `scripts/train_text_eot.py`, `scripts/eval_hybrid.py`,
  `scripts/nlp_diagnostics.py`, `scripts/eval_hybrid_base_test.py`;
- DUSHa и телефония: `scripts/text_hybrid_our_data.py {train,report,audit,summary}`;
- код: `semantic_vad/text_classifier.py`, `semantic_vad/fusion.py`,
  `semantic_vad/domain.py` (`behavior_label`);
- артефакты Smart Turn в `docs/eval_results/`: `text_eot_*.json`,
  `text_base_test_s*.json`, `hybrid_{val,test}.json`, `hybrid_base_test.json`, `diag_*.json`;
- артефакты DUSHa и телефонии там же: `hybrid_our_data.json` (метрики и интервалы),
  `text_runs_our_data.json` (конфигурации запусков), `text_data_audit.json` (аудит).

Итог: на Smart Turn значимой добавки нет; на DUSHa и телефонии гибрид лучше аудио
по меткам LLM (ROC AUC +7,6 и +5,0 п.п. с `rubert-tiny2`), но метки поставлены по
тексту. По поведенческой метке на телефонии гибрид хуже аудио (−5,1 п.п.), поэтому
польза текста не подтверждена.

## Разметка и фиксация

- LLM-разметчик: `scripts/dusha_label.py` (OpenAI-совместимый прокси, адрес из
  `CLOSECHAT_BASE_URL`, модель `Qwen3.8-Flash-Next-FP8`, temperature 0,
  `enable_thinking=false`; согласие меток при повторе 93,2 % на 1 248 сниппетах).
- Фиксация датасета: `scripts/dusha_freeze.py --final` → `docs/dataset_dusha.md`.
- Манифест релиза: `scripts/release_manifest.py` → `docs/release_manifest.md` +
  `data/release/manifest.json` (пофайловые sha256, структура S3).
