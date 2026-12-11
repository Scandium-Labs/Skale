"""Model-agnostic interpretability helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "PermutationImportance",
    "PartialDependence",
    "permutation_importance",
    "partial_dependence",
]


@dataclass(slots=True)
class PermutationImportance:
    baseline: float
    feature_names: list[str]
    means: dict[str, float]
    stds: dict[str, float]

    def summary(self) -> str:
        lines = [f"Permutation importance (baseline={self.baseline:.4f})"]
        for name in sorted(self.means, key=lambda item: self.means[item], reverse=True):
            lines.append(f"  {name:<20} {self.means[name]:+.4f} ± {self.stds[name]:.4f}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "baseline": self.baseline,
            "features": {
                name: {"mean": self.means[name], "std": self.stds[name]}
                for name in self.feature_names
            },
        }


@dataclass(slots=True)
class PartialDependence:
    feature: int
    grid: np.ndarray
    average: np.ndarray

    def to_dict(self) -> dict:
        return {
            "feature": self.feature,
            "grid": self.grid.tolist(),
            "average": self.average.tolist(),
        }


def permutation_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    metric,
    n_repeats: int = 5,
    seed: int = 0,
    higher_is_better: bool = True,
    feature_names: list[str] | None = None,
) -> PermutationImportance:
    """Measure metric degradation when each feature is shuffled.

    A positive importance means shuffling the feature hurt the metric (for a
    higher-is-better metric).  Correlated features can share importance, so this
    is not a causal attribution method.
    """

    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    if X_arr.ndim != 2:
        raise ValueError("X must be 2-D")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    names = feature_names or [f"x{i}" for i in range(X_arr.shape[1])]
    if len(names) != X_arr.shape[1]:
        raise ValueError("feature_names length must match X")
    rng = np.random.default_rng(seed)
    baseline = float(metric(y_arr, model.predict(X_arr)))
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for index, name in enumerate(names):
        scores = []
        for _ in range(n_repeats):
            shuffled = X_arr.copy()
            rng.shuffle(shuffled[:, index])
            score = float(metric(y_arr, model.predict(shuffled)))
            scores.append(baseline - score if higher_is_better else score - baseline)
        means[name] = float(np.mean(scores))
        stds[name] = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
    return PermutationImportance(baseline, list(names), means, stds)


def partial_dependence(
    model,
    X: np.ndarray,
    feature: int,
    grid: np.ndarray | None = None,
    n_points: int = 20,
    response: str = "predict",
    positive_index: int = 1,
) -> PartialDependence:
    """Average predictions while sweeping one feature over a grid.

    ``response="predict_proba"`` requires the model to expose probabilities and
    selects ``positive_index``.
    """

    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X must be 2-D")
    if not 0 <= feature < X_arr.shape[1]:
        raise ValueError("feature index out of range")
    if response not in {"predict", "predict_proba"}:
        raise ValueError("response must be 'predict' or 'predict_proba'")
    if grid is None:
        grid_arr = np.linspace(X_arr[:, feature].min(), X_arr[:, feature].max(), n_points)
    else:
        grid_arr = np.asarray(grid, dtype=float)
    averaged = []
    for value in grid_arr:
        altered = X_arr.copy()
        altered[:, feature] = value
        if response == "predict":
            predictions = np.asarray(model.predict(altered))
        else:
            probabilities = np.asarray(model.predict_proba(altered))
            predictions = probabilities[:, positive_index]
        averaged.append(float(np.mean(predictions)))
    return PartialDependence(feature, grid_arr, np.asarray(averaged))
