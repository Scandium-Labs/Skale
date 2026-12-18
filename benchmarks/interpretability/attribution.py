"""Reproducible attribution sanity benchmark for permutation and integrated gradients."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from skale import __version__
from skale.data import StandardScaler, make_moons, stratified_split
from skale.evaluation import accuracy_score
from skale.interpretability import integrated_gradients, permutation_importance
from skale.math_engine import stable_sigmoid
from skale.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
from skale.reporting import to_serialisable
from skale.training import Trainer


class ThresholdPredictor:
    """Wrap a logit-output tensor model for label-level permutation importance."""

    def __init__(self, model: Sequential) -> None:
        self.model = model

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = np.asarray(self.model.predict(np.asarray(X, dtype=float)))
        return (stable_sigmoid(logits).ravel() >= 0.5).astype(int)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/interpretability"))
    args = parser.parse_args()
    if args.epochs < 1 or args.repeats < 1:
        parser.error("--epochs and --repeats must be positive")

    dataset = make_moons(n_samples=300, noise=0.2, seed=args.seed)
    train, test = stratified_split(dataset, test_size=0.2, seed=args.seed)
    scaler = StandardScaler().fit(train.X)
    train_X = scaler.transform(train.X)
    test_X = scaler.transform(test.X)
    model = Sequential(
        [
            Dense(2, 8, seed=args.seed),
            ReLU(),
            Dense(8, 1, seed=args.seed + 1),
        ]
    )
    Trainer(
        model,
        Adam(model.parameters(), learning_rate=0.01),
        BCEWithLogitsLoss(),
        seed=args.seed,
    ).fit(train_X, train.y.astype(float), epochs=args.epochs, batch_size=32, verbose=0)

    predictor = ThresholdPredictor(model)
    importance = permutation_importance(
        predictor,
        test_X,
        test.y,
        accuracy_score,
        n_repeats=args.repeats,
        seed=args.seed,
        feature_names=["x0", "x1"],
    )
    samples = test_X[:8]
    attribution = integrated_gradients(
        model,
        samples,
        baseline=np.zeros_like(samples),
        steps=32,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "attribution-sanity",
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
            "epochs": args.epochs,
            "permutation_repeats": args.repeats,
            "integrated_gradients_steps": 32,
            "seed": args.seed,
            "note": "Sanity check; attribution is relative to the chosen baseline and is not causal.",
        },
        "test_accuracy": accuracy_score(test.y, predictor.predict(test_X)),
        "permutation_importance": importance.to_dict(),
        "integrated_gradients": attribution.to_dict(),
    }
    (args.output / "results.json").write_text(
        json.dumps(to_serialisable(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    lines = [
        "# Attribution sanity benchmark",
        "",
        f"- Dataset: synthetic moons ({dataset.n_samples} samples, seed {args.seed})",
        f"- Test accuracy: {payload['test_accuracy']:.4f}",
        f"- Integrated Gradients completeness error: {attribution.completeness_error:+.6f}",
        "",
        "## Permutation importance",
        "",
        "| Feature | Mean | Std |",
        "| --- | --- | --- |",
    ]
    for name in importance.feature_names:
        lines.append(f"| {name} | {importance.means[name]:+.6f} | {importance.stds[name]:.6f} |")
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output / 'report.md'} and {args.output / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
