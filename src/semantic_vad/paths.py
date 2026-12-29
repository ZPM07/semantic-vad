"""Канонические пути проекта: данные, веса, документация.

Импортируется всем пакетом и скриптами; абсолютные пути вне этого модуля не
используются. Тяжёлые каталоги (data/, weights/) в git не входят.
"""

from pathlib import Path


def find_project_root(current_path: Path) -> Path:
    """Корень проекта: ближайший предок с .git или pyproject.toml."""
    for parent in [current_path, *current_path.parents]:
        if (parent / ".git").exists() or (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("корень проекта не найден")


PROJECT_ROOT = find_project_root(Path(__file__).resolve())

# Данные: бенчмарк и рабочие наборы (gitignored)
DATA_DIR = PROJECT_ROOT / "data"
SMART_TURN_TEST_RUS_DIR = DATA_DIR / "smart_turn_v3.2_test_rus"
SMART_TURN_TRAIN_RUS_DIR = DATA_DIR / "smart_turn_v3.2_train_rus"
EVAL_RESULTS_DIR = DATA_DIR / "eval_results"
DUSHA_RAW_DIR = (
    DATA_DIR / "dusha_raw"
)  # HF-зеркало xbgoose/dusha (parquet), рабочая копия DUSHa
DUSHA_DIR = DATA_DIR / "dusha"  # рабочий набор: wav16k/, stt/, vad_segments/, манифест
DOMAIN_DEMO_DIR = DATA_DIR / "domain_demo"  # двухканальные демки: DataHive, InfoBayAI

# Веса: скачанные модели и дообученные чекпойнты (gitignored)
WEIGHTS_DIR = PROJECT_ROOT / "weights"
SMART_TURN_WEIGHTS_DIR = WEIGHTS_DIR / "smart_turn"
GIGAAM_WEIGHTS_DIR = WEIGHTS_DIR / "gigaam"

# Локальные отчёты (генерируются скриптами, в git не входят)
DOCS_DIR = PROJECT_ROOT / "docs" / "research"

# Рабочие каталоги создаём заранее: скрипты пишут в них без промежуточных mkdir
for directory in (
    DATA_DIR,
    SMART_TURN_TEST_RUS_DIR,
    SMART_TURN_TRAIN_RUS_DIR,
    EVAL_RESULTS_DIR,
    DUSHA_RAW_DIR,
    DUSHA_DIR,
    WEIGHTS_DIR,
    SMART_TURN_WEIGHTS_DIR,
    GIGAAM_WEIGHTS_DIR,
    DOCS_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
