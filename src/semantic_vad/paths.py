from pathlib import Path


def find_project_root(current_path: Path) -> Path:
    for parent in [current_path, *current_path.parents]:
        if (parent / ".git").exists() or (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("Project root not found")


PROJECT_ROOT = find_project_root(Path(__file__).resolve())

# Data: benchmark datasets and generated sets (gitignored)
DATA_DIR = PROJECT_ROOT / "data"
SMART_TURN_BENCHMARK_DIR = (
    DATA_DIR / "smart_turn_v3.2_test"
)  # pipecat-ai/smart-turn-data-v3.2-test (CC BY 4.0)
SMART_TURN_TEST_RUS_DIR = DATA_DIR / "smart_turn_v3.2_test_rus"
SMART_TURN_TRAIN_RUS_DIR = DATA_DIR / "smart_turn_v3.2_train_rus"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
EVAL_RESULTS_DIR = DATA_DIR / "eval_results"
DUSHA_RAW_DIR = (
    DATA_DIR / "dusha_raw"
)  # HF-зеркало xbgoose/dusha (parquet), рабочая копия DUSHa
DUSHA_DIR = DATA_DIR / "dusha"  # рабочий набор: wav16k/, stt/, vad_segments/, манифест
DOMAIN_DEMO_DIR = DATA_DIR / "domain_demo"  # двухканальные демки: DataHive, InfoBayAI

# Weights: model checkpoints, incl. Smart Turn and fine-tuned GigaAM (gitignored)
WEIGHTS_DIR = PROJECT_ROOT / "weights"
SMART_TURN_WEIGHTS_DIR = WEIGHTS_DIR / "smart_turn"
GIGAAM_WEIGHTS_DIR = WEIGHTS_DIR / "gigaam"

# Docs: research reports, source talks, papers (committed)
DOCS_DIR = PROJECT_ROOT / "docs"
RESEARCH_DOCS_DIR = DOCS_DIR / "research"
PAPERS_DIR = DOCS_DIR

# Code: labeling, evaluation, training (gitignored per project decision)
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

for directory in (
    DATA_DIR,
    SMART_TURN_BENCHMARK_DIR,
    SMART_TURN_TEST_RUS_DIR,
    SMART_TURN_TRAIN_RUS_DIR,
    SYNTHETIC_DIR,
    EVAL_RESULTS_DIR,
    DUSHA_RAW_DIR,
    DUSHA_DIR,
    WEIGHTS_DIR,
    SMART_TURN_WEIGHTS_DIR,
    GIGAAM_WEIGHTS_DIR,
    DOCS_DIR,
    RESEARCH_DOCS_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
