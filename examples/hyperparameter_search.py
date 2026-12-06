"""Hyperparameter search demo with cross-validation."""

from __future__ import annotations

from research_workbench.data import make_blobs
from research_workbench.experiments import grid_search
from research_workbench.models import KNeighborsClassifier


def main() -> None:
    dataset = make_blobs(n_samples=240, centers=2, cluster_std=0.9, seed=1)
    result = grid_search(
        lambda n_neighbors: KNeighborsClassifier(n_neighbors=n_neighbors),
        dataset.X,
        dataset.y,
        {"n_neighbors": [1, 3, 5, 9, 15]},
        n_splits=4,
        seed=1,
    )
    print(result.summary())
    print("\nbest configuration:", result.best_params)


if __name__ == "__main__":
    main()
