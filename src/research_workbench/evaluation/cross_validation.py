"""Cross-validation helpers for repeatable estimator evaluation."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .classification import accuracy_score
from .regression import r2_score

__all__ = ["CrossValidationResult", "cross_validate"]


@dataclass(slots=True)
class CrossValidationResult:
    metrics: dict[str, list[float]]
    n_splits: int
    metric_directions: dict[str, bool] = field(default_factory=dict)

    def mean(self, metric: str) -> float:
        return float(np.mean(self.metrics[metric]))

    def std(self, metric: str) -> float:
        return float(np.std(self.metrics[metric], ddof=1)) if len(self.metrics[metric]) > 1 else 0.0

    def summary(self) -> str:
        lines = [f"{self.n_splits}-fold cross-validation"]
        for metric in self.metrics:
            direction = "↑" if self.metric_directions.get(metric, True) else "↓"
            lines.append(
                f"  {metric:<20} {self.mean(metric):.4f} ± {self.std(metric):.4f} {direction}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "n_splits": self.n_splits,
            "metrics": {name: list(values) for name, values in self.metrics.items()},
            "aggregate": {
                name: {"mean": self.mean(name), "std": self.std(name)} for name in self.metrics
            },
            "metric_directions": dict(self.metric_directions),
        }


def _default_metrics(y: np.ndarray) -> dict[str, Callable]:
    if np.asarray(y).dtype.kind in "iub":
        return {"accuracy": accuracy_score}
    return {"r2": r2_score}


def _make_model(factory, seed: int):
    if callable(factory) and not hasattr(factory, "fit"):
        parameters = inspect.signature(factory).parameters
        if "seed" in parameters:
            return factory(seed=seed)
        return factory()
    import copy

    model = copy.deepcopy(factory)
    if hasattr(model, "seed"):
        model.seed = seed
    return model


def cross_validate(
    model_factory,
    X: np.ndarray,
    y: np.ndarray,
    metrics: dict[str, Callable] | None = None,
    n_splits: int = 5,
    seed: int = 0,
) -> CrossValidationResult:
    """Fit and score independent folds, returning per-fold metrics.

    Preprocessing is the caller's responsibility.  Fit any scaler inside the
    model pipeline or per fold; fitting on the full dataset would leak.
    """

    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    metric_functions = metrics or _default_metrics(y_arr)
    indices = np.arange(X_arr.shape[0])
    scores: dict[str, list[float]] = {name: [] for name in metric_functions}
    directions: dict[str, bool] = {
        "accuracy": True,
        "balanced_accuracy": True,
        "f1": True,
        "r2": True,
        "precision": True,
        "recall": True,
        "mae": False,
        "mse": False,
        "rmse": False,
    }
    for fold, (train_idx, test_idx) in enumerate(_fold_indices(indices, n_splits, seed)):
        model = _make_model(model_factory, seed + fold)
        model.fit(X_arr[train_idx], y_arr[train_idx])
        predictions = model.predict(X_arr[test_idx])
        for name, metric in metric_functions.items():
            scores[name].append(float(metric(y_arr[test_idx], predictions)))
    return CrossValidationResult(
        metrics=scores,
        n_splits=n_splits,
        metric_directions={name: directions.get(name, True) for name in metric_functions},
    )


def _fold_indices(indices: np.ndarray, n_splits: int, seed: int):
    order = np.random.default_rng(seed).permutation(indices.size)
    for test_positions in np.array_split(order, n_splits):
        test_idx = indices[test_positions]
        train_idx = np.setdiff1d(indices, test_idx, assume_unique=True)
        yield train_idx, test_idx
