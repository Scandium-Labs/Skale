"""Classical completion demo: linear SVM and gradient-boosting regression."""

from __future__ import annotations

import numpy as np

from research_workbench.benchmarking import Benchmark
from research_workbench.data import make_blobs
from research_workbench.evaluation import root_mean_squared_error
from research_workbench.models import (
    GradientBoostingRegressor,
    LinearRegression,
    LinearSVC,
    LogisticRegression,
)


def main() -> None:
    dataset = make_blobs(n_samples=300, centers=2, cluster_std=0.8, seed=1)
    results = Benchmark(
        dataset=dataset,
        models=[
            ("logistic", lambda: LogisticRegression(learning_rate=0.5, epochs=300)),
            ("linear_svc", lambda: LinearSVC(C=1.0, learning_rate=0.1, epochs=800, seed=1)),
        ],
        repetitions=2,
        seed=1,
        measure_memory=False,
    ).run()
    print(results.compare())

    rng = np.random.default_rng(2)
    X = rng.uniform(-3, 3, size=(400, 2))
    y = np.sin(X[:, 0]) + 0.5 * np.cos(X[:, 1]) + rng.normal(0, 0.05, 400)
    linear = LinearRegression().fit(X, y)
    boosting = GradientBoostingRegressor(
        n_estimators=80, learning_rate=0.1, max_depth=3, seed=2
    ).fit(X, y)
    print(
        "regression RMSE: linear="
        f"{root_mean_squared_error(y, linear.predict(X)):.4f}, "
        f"gradient_boosting={root_mean_squared_error(y, boosting.predict(X)):.4f}"
    )
    print(f"boosting train loss: {boosting.train_loss_[0]:.4f} -> {boosting.train_loss_[-1]:.4f}")


if __name__ == "__main__":
    main()
