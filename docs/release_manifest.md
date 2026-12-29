# Релизный манифест: датасеты и чекпойнты

Сгенерировано `2026-11-15 12:10 UTC` скриптом `scripts/release_manifest.py`
на коммите `aca8ec1106b14d8fc99303e2a23584dbfeb36189`. Бакет задаётся при выгрузке, структура фиксирована.

## Датасеты

| датасет | файлов | размер | агрегатный sha256 (волны+метаданные) | путь в хранилище |
|---|---|---|---|---|
| dusha_10h_v1 | 20669 | 1.14 ГБ | `f2de17380064134b…` | `s3://<BUCKET>/semantic-vad/datasets/dusha_10h_v1/` |
| domain_demo_v1 | 2898 | 320 МБ | `b44a74b0b2835a54…` | `s3://<BUCKET>/semantic-vad/datasets/domain_demo_v1/` |

Агрегатный хеш: sha256 от конкатенации пофайловых sha256, упорядоченных по пути
(`uv run scripts/release_manifest.py` пересчитывает; пофайловый список — в
`data/release/manifest.json`).

## Чекпойнты

| чекпойнт | размер | sha256 | путь в хранилище |
|---|---|---|---|
| gigaam_eot_4class_domain_lora_best | 24 МБ | `93c14195c8d292d9…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_4class_domain_lora_best/model.pt` |
| gigaam_eot_4class_domain_lora_v2_best | 24 МБ | `a13ad69de4e6d041…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_4class_domain_lora_v2_best/model.pt` |
| gigaam_eot_4class_dusha_lora_best | 24 МБ | `35ab9530d0aa49ba…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_4class_dusha_lora_best/model.pt` |
| gigaam_eot_binary_domain_lora_best | 24 МБ | `8dcc61fd20556d4e…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_binary_domain_lora_best/model.pt` |
| gigaam_eot_binary_domain_lora_v2_best | 24 МБ | `152d17a0714f6579…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_binary_domain_lora_v2_best/model.pt` |
| gigaam_eot_binary_dusha_lora_best | 24 МБ | `b6057b013d672c16…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_binary_dusha_lora_best/model.pt` |
| gigaam_eot_domain_lora_best | 24 МБ | `61d165f48ee7f811…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_domain_lora_best/model.pt` |
| gigaam_eot_domain_lora_v2_best | 24 МБ | `dba035e782a81e6f…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_domain_lora_v2_best/model.pt` |
| gigaam_eot_dusha_lora_best | 24 МБ | `c6164a091fab19cb…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_dusha_lora_best/model.pt` |
| gigaam_eot_lora_best | 22 МБ | `a2375f9f08b41a04…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_lora_best/model.pt` |
| gigaam_eot_lora_best_prosody_s1 | 22 МБ | `4811cc1df1d0b3ce…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_lora_best_prosody_s1/model.pt` |
| gigaam_eot_lora_best_prosody_s2 | 22 МБ | `8868ce5247cbddb5…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_lora_best_prosody_s2/model.pt` |
| gigaam_eot_lora_best_prosody_s42 | 22 МБ | `74a6ed509b16cc85…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_lora_best_prosody_s42/model.pt` |
| gigaam_eot_lora_best_s1 | 22 МБ | `48e22cfcaa4acdb4…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_lora_best_s1/model.pt` |
| gigaam_eot_lora_best_s2 | 22 МБ | `0bbed3c9c0992b93…` | `s3://<BUCKET>/semantic-vad/checkpoints/gigaam_eot_lora_best_s2/model.pt` |

Базовые веса GigaAM в релиз не входят (MIT, public HF): `uv run scripts/download_weights.py gigaam-ctc`.
