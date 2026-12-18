"""Smoke tests for the committed reference benchmark scripts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("sklearn")

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = [
    ("classification/logistic_regression.py", ["--repetitions", "2"]),
    ("regression/linear_regression.py", ["--repetitions", "2"]),
    ("clustering/kmeans.py", ["--repetitions", "2"]),
    ("neural_networks/mlp_training.py", ["--repetitions", "2"]),
    ("robustness/noise_and_missing.py", ["--repeats", "2"]),
    ("interpretability/attribution.py", ["--epochs", "5", "--repeats", "2"]),
    ("optimization/optimizers.py", ["--iterations", "20"]),
    ("statistical_validation/coverage.py", ["--simulations", "20"]),
]


@pytest.mark.parametrize("script,args", SCRIPTS)
def test_reference_benchmark_script_runs(script, args, tmp_path):
    output = tmp_path / "results"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / script),
            *args,
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert payload["version"]
    assert payload["protocol"]
    assert (output / "report.md").exists()
