"""Nested cross-validation separating selection from performance estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..experiments.search import grid_search
from .cross_validation import _default_metrics

__all__ = ["NestedCVResult", "nested_cross_validate"]


@dataclass(slots=True)
class NestedCVResult:
    metrics: dict[str, list[float]]
    selected_params: list[dict[str, Any]]
    inner_best_scores: list[float]
    n_splits: int
    inner_splits: int
    metric: str
    higher_is_better: bool

    def mean(self, metric: str | None = None) -> float:
        name = metric or self.metric
        return float(np.mean(self.metrics[name]))

    def std(self, metric: str | None = None) -> float:
        name = metric or self.metric
        values = self.metrics[name]
        return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    def summary(self) -> str:
        lines = [
            f"nested CV: outer={self.n_splits}, inner={self.inner_splits}, metric={self.metric}",
            f"outer estimate: {self.mean():.4f} ± {self.std():.4f}",
        ]
        for index, params in enumerate(self.selected_params, start=1):
            lines.append(
                f"  fold {index}: inner={self.inner_best_scores[index - 1]:.4f} "
                f"outer={self.metrics[self.metric][index - 1]:.4f} params={params}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "n_splits": self.n_splits,
            "inner_splits": self.inner_splits,
            "metric": self.metric,
            "higher_is_better": self.higher_is_better,
            "metrics": {name: list(values) for name, values in self.metrics.items()},
            "selected_params": [dict(params) for params in self.selected_params],
            "inner_best_scores": list(self.inner_best_scores),
            "outer_mean": self.mean(),
            "outer_std": self.std(),
        }


def nested_cross_validate(
    estimator_factory,
    param_grid: dict[str, list[Any]],
    X: np.ndarray,
    y: np.ndarray,
    outer_splits: int = 5,
    inner_splits: int = 3,
    metrics=None,
    seed: int = 0,
    metric_name: str | None = None,
) -> NestedCVResult:
    """Select hyperparameters inside each outer training fold.

    The outer test fold is never passed to the inner search or used to select
    parameters.  This is a small in-process implementation, not a distributed
    search framework.
    """

    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    if outer_splits < 2 or inner_splits < 2:
        raise ValueError("outer_splits and inner_splits must be >= 2")
    metric_functions = metrics or _default_metrics(y_arr)
    rng = np.random.default_rng(seed)
    order = rng.permutation(X_arr.shape[0])
    folds = np.array_split(order, outer_splits)
    outer_scores: dict[str, list[float]] = {name: [] for name in metric_functions}
    selected: list[dict[str, Any]] = []
    inner_bests: list[float] = []
    metric = metric_name
    direction = True

    for fold_index, test_index in enumerate(folds):
        train_index = np.setdiff1d(order, test_index, assume_unique=True)
        search = grid_search(
            lambda **params: estimator_factory(**params),
            X_arr[train_index],
            y_arr[train_index],
            param_grid,
            metrics=metric_functions,
            n_splits=inner_splits,
            seed=seed + fold_index,
            metric_name=metric,
        )
        metric = search.metric
        direction = search.higher_is_better
        selected.append(dict(search.best_params))
        inner_bests.append(float(search.best_score))
        model = estimator_factory(**search.best_params)
        model.fit(X_arr[train_index], y_arr[train_index])
        predictions = model.predict(X_arr[test_index])
        for name, metric_function in metric_functions.items():
            outer_scores[name].append(float(metric_function(y_arr[test_index], predictions)))

    return NestedCVResult(
        metrics=outer_scores,
        selected_params=selected,
        inner_best_scores=inner_bests,
        n_splits=outer_splits,
        inner_splits=inner_splits,
        metric=metric or next(iter(metric_functions)),
        higher_is_better=direction,
    )
