"""Controlled grid and random hyperparameter search with cross-validation."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..evaluation.cross_validation import cross_validate

__all__ = ["SearchResult", "grid_search", "random_search"]


@dataclass(slots=True)
class SearchResult:
    metric: str
    higher_is_better: bool
    best_params: dict[str, Any]
    best_score: float
    results: list[dict[str, Any]]
    n_splits: int
    strategy: str

    def summary(self) -> str:
        lines = [
            f"{self.strategy} search on {self.metric} "
            f"({self.n_splits}-fold; higher_is_better={self.higher_is_better})",
            f"best score: {self.best_score:.4f}",
            f"best params: {self.best_params}",
            "",
            "top candidates:",
        ]
        for result in sorted(
            self.results, key=lambda item: item["mean"], reverse=self.higher_is_better
        )[:5]:
            lines.append(f"  {result['mean']:.4f} ± {result['std']:.4f}  {result['params']}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "strategy": self.strategy,
            "metric": self.metric,
            "higher_is_better": self.higher_is_better,
            "best_params": dict(self.best_params),
            "best_score": self.best_score,
            "n_splits": self.n_splits,
            "results": [dict(result) for result in self.results],
        }


def _run_configs(
    model_factory,
    X: np.ndarray,
    y: np.ndarray,
    configs: list[dict[str, Any]],
    metrics,
    n_splits: int,
    seed: int,
    metric_name: str | None,
    strategy: str,
) -> SearchResult:
    results: list[dict[str, Any]] = []
    metric = metric_name
    direction = True
    for config in configs:
        cv = cross_validate(
            lambda config=config: model_factory(**config),
            X,
            y,
            metrics=metrics,
            n_splits=n_splits,
            seed=seed,
        )
        if metric is None:
            metric = next(iter(cv.metrics))
        direction = cv.metric_directions.get(metric, True)
        clean_config = {
            key: (value.item() if isinstance(value, np.generic) else value)
            for key, value in config.items()
        }
        results.append(
            {
                "params": clean_config,
                "mean": cv.mean(metric),
                "std": cv.std(metric),
            }
        )
    if not results or metric is None:
        raise ValueError("search produced no results")
    best = (
        max(results, key=lambda item: item["mean"])
        if direction
        else min(results, key=lambda item: item["mean"])
    )
    return SearchResult(
        metric=metric,
        higher_is_better=direction,
        best_params=dict(best["params"]),
        best_score=float(best["mean"]),
        results=results,
        n_splits=n_splits,
        strategy=strategy,
    )


def grid_search(
    model_factory,
    X: np.ndarray,
    y: np.ndarray,
    param_grid: dict[str, list[Any]],
    metrics=None,
    n_splits: int = 3,
    seed: int = 0,
    metric_name: str | None = None,
) -> SearchResult:
    """Evaluate the Cartesian product of parameter values."""

    if not param_grid:
        raise ValueError("param_grid must not be empty")
    keys = list(param_grid)
    for key, values in param_grid.items():
        if not values:
            raise ValueError(f"parameter {key!r} has no candidate values")
    configs = [
        dict(zip(keys, values, strict=True))
        for values in itertools.product(*(param_grid[key] for key in keys))
    ]
    return _run_configs(model_factory, X, y, configs, metrics, n_splits, seed, metric_name, "grid")


def random_search(
    model_factory,
    X: np.ndarray,
    y: np.ndarray,
    param_distributions: dict[str, list[Any]],
    n_iter: int = 10,
    metrics=None,
    n_splits: int = 3,
    seed: int = 0,
    metric_name: str | None = None,
) -> SearchResult:
    """Sample distinct configurations from per-parameter value lists."""

    if n_iter < 1:
        raise ValueError("n_iter must be >= 1")
    if not param_distributions:
        raise ValueError("param_distributions must not be empty")
    rng = np.random.default_rng(seed)
    keys = list(param_distributions)
    configs: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    attempts = 0
    while len(configs) < n_iter and attempts < n_iter * 20:
        attempts += 1
        values = tuple(rng.choice(param_distributions[key]) for key in keys)
        if values in seen:
            continue
        seen.add(values)
        configs.append(dict(zip(keys, values, strict=True)))
    if not configs:
        raise ValueError("could not draw any configurations")
    return _run_configs(
        model_factory, X, y, configs, metrics, n_splits, seed, metric_name, "random"
    )
