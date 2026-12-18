"""Reproducible robustness screen under feature noise and missing values."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from skale import __version__
from skale.data import StandardScaler, make_moons, stratified_split
from skale.evaluation import accuracy_score, missing_value_robustness, noise_robustness
from skale.models import LogisticRegression
from skale.reporting import to_serialisable


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-std", type=float, default=0.25)
    parser.add_argument("--missing-fraction", type=float, default=0.15)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/robustness"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    dataset = make_moons(n_samples=600, noise=0.2, seed=args.seed)
    train, test = stratified_split(dataset, test_size=0.2, seed=args.seed)
    scaler = StandardScaler().fit(train.X)
    train_X = scaler.transform(train.X)
    test_X = scaler.transform(test.X)
    model = LogisticRegression(learning_rate=0.5, epochs=500).fit(train_X, train.y)

    noise = noise_robustness(
        model,
        test_X,
        test.y,
        accuracy_score,
        noise_std=args.noise_std,
        n_repeats=args.repeats,
        seed=args.seed,
    )
    missing = missing_value_robustness(
        model,
        test_X,
        test.y,
        accuracy_score,
        missing_fraction=args.missing_fraction,
        n_repeats=args.repeats,
        seed=args.seed,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "robustness-screen",
        "version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "dataset": {
            "name": "synthetic-moons",
            "n_samples": dataset.n_samples,
            "seed": args.seed,
        },
        "protocol": {
            "split": "stratified 80/20",
            "noise_std": args.noise_std,
            "missing_fraction": args.missing_fraction,
            "repeats": args.repeats,
            "seed": args.seed,
            "note": "Synthetic robustness screen, not a guarantee for other data.",
        },
        "results": {
            "noise": noise.to_dict(),
            "missing_values": missing.to_dict(),
        },
    }
    (args.output / "results.json").write_text(
        json.dumps(to_serialisable(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    lines = [
        "# Robustness screen",
        "",
        f"- Dataset: synthetic moons ({dataset.n_samples} samples, seed {args.seed})",
        f"- Noise standard deviation: {args.noise_std}",
        f"- Missing fraction: {args.missing_fraction}",
        f"- Repeats: {args.repeats}",
        "",
        "| Perturbation | Clean | Perturbed mean | Perturbed std | Relative drop |",
        "| --- | --- | --- | --- | --- |",
        f"| Gaussian noise | {noise.clean:.4f} | {noise.perturbed_mean:.4f} | "
        f"{noise.perturbed_std:.4f} | {noise.relative_drop:.2%} |",
        f"| Missing values | {missing.clean:.4f} | {missing.perturbed_mean:.4f} | "
        f"{missing.perturbed_std:.4f} | {missing.relative_drop:.2%} |",
    ]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output / 'report.md'} and {args.output / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
