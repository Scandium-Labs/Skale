"""Reproducible MLP training comparison: SKALE vs scikit-learn."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from skale import __version__
from skale.benchmarking import Benchmark
from skale.data import StandardScaler, make_moons
from skale.evaluation import accuracy_score, f1_score
from skale.math_engine import stable_sigmoid
from skale.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
from skale.reporting import to_serialisable
from skale.training import Trainer


class SkaleMLP:
    """Small sklearn-compatible wrapper around SKALE MLP training."""

    def __init__(self, seed: int = 0, epochs: int = 80, hidden: int = 16) -> None:
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.hidden = int(hidden)

    def fit(self, X: np.ndarray, y: np.ndarray) -> SkaleMLP:
        self.scaler = StandardScaler().fit(X)
        X_scaled = self.scaler.transform(X)
        self.model = Sequential(
            [
                Dense(X_scaled.shape[1], self.hidden, seed=self.seed),
                ReLU(),
                Dense(self.hidden, 1, seed=self.seed + 1),
            ]
        )
        Trainer(
            self.model,
            Adam(self.model.parameters(), learning_rate=0.01),
            BCEWithLogitsLoss(),
            seed=self.seed,
        ).fit(X_scaled, np.asarray(y, dtype=float), epochs=self.epochs, batch_size=32, verbose=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = self.model.predict(self.scaler.transform(X))
        return (stable_sigmoid(np.asarray(logits)).ravel() >= 0.5).astype(int)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/mlp"))
    args = parser.parse_args()
    if args.repetitions < 2:
        parser.error("--repetitions must be at least 2")

    try:
        from sklearn.neural_network import MLPClassifier
    except ImportError:
        print("Install the reference extra: pip install -e '.[reference]'", file=sys.stderr)
        return 1

    dataset = make_moons(n_samples=400, noise=0.2, seed=args.seed)
    results = Benchmark(
        dataset=dataset,
        models=[
            ("skale-mlp", lambda seed: SkaleMLP(seed=seed, epochs=80, hidden=16)),
            (
                "sklearn-mlp",
                lambda seed: MLPClassifier(
                    hidden_layer_sizes=(16,),
                    max_iter=500,
                    random_state=seed,
                ),
            ),
        ],
        metrics={"accuracy": accuracy_score, "macro_f1": f1_score},
        repetitions=args.repetitions,
        seed=args.seed,
        task="classification",
        split_strategy="resample",
        measure_memory=False,
    ).run()
    comparison = results.statistical_compare(
        baseline_model="skale-mlp",
        metrics=["accuracy", "macro_f1"],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "mlp-classification",
        "version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "dataset": {
            "name": "synthetic-moons",
            "n_samples": dataset.n_samples,
            "seed": args.seed,
        },
        "protocol": results.protocol,
        "runs": [run.to_dict() for run in results.runs],
        "aggregate": results.aggregate(),
        "comparison": {metric: value.to_dict() for metric, value in comparison.items()},
        "note": "Initialisation and optimiser defaults differ; compare under matched protocol only.",
    }
    (args.output / "results.json").write_text(
        json.dumps(to_serialisable(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    results.report(
        args.output / "report.md",
        fmt="md",
        baseline_model="skale-mlp",
        metrics=["accuracy", "macro_f1"],
    )
    print(f"wrote {args.output / 'report.md'} and {args.output / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
