"""Simulation evidence for benchmark interval coverage and family-wise error."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np

from skale import __version__
from skale.benchmarking import holm_bonferroni, paired_difference_statistics


def coverage_simulation(simulations: int, seed: int) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    rows = []
    for n_pairs in (5, 10, 30):
        hits = 0
        for _ in range(simulations):
            baseline = rng.normal(size=n_pairs)
            candidate = rng.normal(size=n_pairs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                stats = paired_difference_statistics(
                    baseline,
                    candidate,
                    bootstrap_repetitions=500,
                )
            hits += int(stats["ci_lower"] <= 0.0 <= stats["ci_upper"])
        rows.append(
            {
                "n_pairs": n_pairs,
                "simulations": simulations,
                "coverage": hits / simulations,
            }
        )
    return rows


def familywise_error_simulation(simulations: int, candidates: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    rejections = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for _ in range(simulations):
            baseline = rng.normal(size=10)
            p_values = [
                paired_difference_statistics(baseline, rng.normal(size=10))["p_value"]
                for _ in range(candidates)
            ]
            rejections += int(any(value < 0.05 for value in holm_bonferroni(p_values)))
    return rejections / simulations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/statistics"))
    args = parser.parse_args()
    if args.simulations < 20:
        parser.error("--simulations must be at least 20")

    coverage = coverage_simulation(args.simulations, args.seed)
    familywise = familywise_error_simulation(args.simulations, 4, args.seed + 1)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "statistical-validation",
        "version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "protocol": {
            "simulations": args.simulations,
            "seed": args.seed,
            "null": "independent standard-normal paired differences",
            "family": "4 candidates versus one baseline",
            "correction": "Holm",
        },
        "coverage": coverage,
        "familywise_rejection_rate": familywise,
    }
    (args.output / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    lines = [
        "# Statistical validation benchmark",
        "",
        f"- Simulations per case: {args.simulations}",
        f"- Seed: {args.seed}",
        "- Null: independent standard-normal paired differences.",
        "",
        "| Pairs | Nominal coverage | Simulated coverage |",
        "| --- | --- | --- |",
    ]
    for row in coverage:
        lines.append(f"| {row['n_pairs']} | 0.95 | {row['coverage']:.4f} |")
    lines += [
        "",
        f"Holm family-wise rejection rate under the null: {familywise:.4f}",
    ]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output / 'report.md'} and {args.output / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
