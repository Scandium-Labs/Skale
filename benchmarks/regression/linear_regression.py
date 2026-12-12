"""Reproducible SKALE-versus-scikit-learn linear-regression comparison."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from skale import __version__
from skale.benchmarking import Benchmark
from skale.data import make_regression
from skale.evaluation import mean_squared_error, r2_score
from skale.models import LinearRegression
from skale.reporting import to_serialisable


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/linear-regression"))
    args = parser.parse_args()
    if args.repetitions < 2:
        parser.error("--repetitions must be at least 2")

    try:
        from sklearn.linear_model import LinearRegression as SklearnLinearRegression
    except ImportError:
        print("Install the reference extra: pip install -e '.[reference]'", file=sys.stderr)
        return 1

    dataset = make_regression(
        n_samples=600,
        n_features=5,
        noise=0.5,
        seed=args.seed,
    )
    results = Benchmark(
        dataset=dataset,
        models=[
            ("skale-linear", lambda: LinearRegression()),
            ("sklearn-linear", lambda: SklearnLinearRegression()),
        ],
        metrics={"mse": mean_squared_error, "r2": r2_score},
        repetitions=args.repetitions,
        seed=args.seed,
        task="regression",
        split_strategy="resample",
        measure_memory=False,
    ).run()

    comparison = results.statistical_compare(
        baseline_model="skale-linear",
        metrics=["mse", "r2"],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "linear-regression",
        "version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "dataset": {
            "name": "synthetic-linear",
            "n_samples": dataset.n_samples,
            "n_features": dataset.X.shape[1],
            "noise": 0.5,
            "seed": args.seed,
        },
        "protocol": results.protocol,
        "runs": [run.to_dict() for run in results.runs],
        "aggregate": results.aggregate(),
        "comparison": {metric: value.to_dict() for metric, value in comparison.items()},
    }
    (args.output / "results.json").write_text(
        json.dumps(to_serialisable(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    results.report(
        args.output / "report.md",
        fmt="md",
        baseline_model="skale-linear",
        metrics=["mse", "r2"],
    )
    print(f"wrote {args.output / 'report.md'} and {args.output / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
