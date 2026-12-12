"""Examples must stay executable and methodologically sound."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ["quickstart.py", "neural_network.py"]


@pytest.mark.parametrize("example", EXAMPLES)
def test_example_runs(example, tmp_path):
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / example)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_neural_network_example_does_not_validate_on_test():
    source = (REPO_ROOT / "examples" / "neural_network.py").read_text(encoding="utf-8")
    assert "validation_data=(validation_X" in source
    assert "validation_data=(scaler.transform(test.X)" not in source
    assert "StandardScaler().fit(train.X)" in source


def test_readme_neural_network_snippet_does_not_validate_on_test():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "validation_data=(scaler.transform(validation.X)" in readme
    assert "validation_data=(scaler.transform(test.X)" not in readme
    assert "StandardScaler().fit(train.X)" in readme
