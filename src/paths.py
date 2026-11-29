"""Совместимость: пути проекта импортируются из пакета semantic_vad."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from semantic_vad.paths import *  # noqa: F401,F403
from semantic_vad.paths import PROJECT_ROOT  # noqa: F401
