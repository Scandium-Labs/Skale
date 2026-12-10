"""Run every example script in order, stopping on the first failure."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

EXAMPLES = [
    "quickstart.py",
    "assistant_context.py",
    "classical_completion.py",
    "transformer_blocks.py",
    "recurrent_layers.py",
    "hyperparameter_search.py",
    "research_workflow.py",
    "rl_gridworld.py",
    "model_breadth.py",
    "math_tour.py",
    "logistic_regression.py",
    "optimiser_lab.py",
    "neural_network.py",
    "diagnostics_lab.py",
    "benchmark_studio.py",
    "assistant_demo.py",
    "benchmark_suite.py",
    "model_adapters.py",
]


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    for name in EXAMPLES:
        script = root / "examples" / name
        print(f"\n=== {name} ===")
        result = subprocess.run([sys.executable, str(script)], cwd=root)
        if result.returncode != 0:
            print(f"FAILED: {name}")
            return result.returncode
    print("\nAll examples completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
