import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from nlp_diagnostics import is_notable  # noqa: E402


def test_notable_needs_both_size_and_ci():
    assert is_notable({"point": 0.02, "ci_low": 0.001})
    assert not is_notable({"point": 0.019, "ci_low": 0.01})
    assert not is_notable({"point": 0.05, "ci_low": -0.001})
