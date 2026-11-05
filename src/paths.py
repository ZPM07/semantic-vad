"""Compatibility shim: import paths from the semantic_vad package."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from semantic_vad.paths import *  # noqa: F401,F403
from semantic_vad.paths import PROJECT_ROOT  # noqa: F401
