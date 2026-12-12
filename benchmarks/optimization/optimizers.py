"""Reproducible optimizer convergence on analytic objectives."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from skale import __version__
from skale.math_engine import get_objective, gradient_descent
from skale.reporting import to_serialisable

METHODS = ("gd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/optimizers"))
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")

    rows = []
    for objective_name in ("quadratic", "rosenbrock"):
        objective = get_objective(objective_name)
        initial = objective.minimum + 1.0
        for method in METHODS:
            result = gradient_descent(
                objective_name,
                initial_point=initial,
                learning_rate=0.01,
                iterations=args.iterations,
                method=method,
                seed=args.seed,
            )
            rows.append(
                {
                    "objective": objective_name,
                    "method": method,
                    "initial_loss": float(objective.value(initial)),
                    "final_loss": float(result.losses[-1]),
                    "distance_to_minimum": float(
                        np.linalg.norm(result.final_point - objective.minimum)
                    ),
                    "converged": bool(result.converged),
                    "finite": bool(np.isfinite(result.losses[-1])),
                    "iterations": int(result.iterations),
                }
            )

    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "optimizer-convergence",
        "version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "protocol": {
            "iterations": args.iterations,
            "learning_rate": 0.01,
            "seed": args.seed,
            "initial_point": "objective minimum + 1",
        },
        "results": rows,
    }
    (args.output / "results.json").write_text(
        json.dumps(to_serialisable(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    lines = [
        "# Optimizer convergence benchmark",
        "",
        f"- Iterations: {args.iterations}",
        "- Learning rate: 0.01",
        f"- Seed: {args.seed}",
        "",
        "| Objective | Method | Initial loss | Final loss | Distance to minimum |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['objective']} | {row['method']} | {row['initial_loss']:.6g} | "
            f"{row['final_loss']:.6g} | {row['distance_to_minimum']:.6g} |"
        )
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output / 'report.md'} and {args.output / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
