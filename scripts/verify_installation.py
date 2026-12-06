"""Verify an installation and run a tiny training smoke test."""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    print(f"python: {sys.version.split()[0]}")
    required = ["numpy", "scipy", "pandas", "typer"]
    for name in required:
        try:
            module = __import__(name)
            print(f"  {name:<12} {getattr(module, '__version__', 'ok')}")
        except Exception as exc:
            print(f"  {name:<12} MISSING ({exc})")
            return 1

    optional = ["matplotlib", "plotly", "streamlit", "sklearn", "torch"]
    for name in optional:
        try:
            module = __import__(name)
            print(f"  {name:<12} {getattr(module, '__version__', 'ok')} (optional)")
        except Exception:
            print(f"  {name:<12} not installed (optional)")

    from research_workbench.data import make_xor
    from research_workbench.evaluation import accuracy_score
    from research_workbench.math_engine import stable_sigmoid
    from research_workbench.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
    from research_workbench.training import Trainer

    dataset = make_xor(n_samples=160, noise=0.05, seed=0)
    model = Sequential([Dense(2, 16, seed=0), ReLU(), Dense(16, 1, seed=1)])
    trainer = Trainer(
        model,
        Adam(model.parameters(), 0.01),
        BCEWithLogitsLoss(),
        metrics={
            "accuracy": lambda y, p: accuracy_score(
                y.ravel(), (stable_sigmoid(p).ravel() >= 0.5).astype(int)
            )
        },
        seed=0,
    )
    history = trainer.fit(dataset.X, dataset.y.astype(float), epochs=40, batch_size=32)
    accuracy = accuracy_score(
        dataset.y, (stable_sigmoid(model.predict(dataset.X).ravel()) >= 0.5).astype(int)
    )
    loss = history.train_loss[-1]
    print(f"\nsmoke test: final loss={loss:.4f}, accuracy={accuracy:.3f}")
    if not np.isfinite(loss) or accuracy < 0.8:
        print("smoke test FAILED")
        return 1
    print("installation OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
