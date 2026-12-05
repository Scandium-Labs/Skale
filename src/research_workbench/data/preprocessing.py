"""Feature preprocessing with explicit fit/transform state.

Every transformer follows the same contract: ``fit`` learns parameters *only*
from training data, ``transform`` applies them, and ``fit_transform`` is provided
for convenience.  This is what prevents the most common form of data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..exceptions import DataError
from .dataset import Dataset

__all__ = ["StandardScaler", "MinMaxScaler", "OneHotEncoder", "Pipeline"]


@dataclass(slots=True)
class StandardScaler:
    """``z = (x − μ) / σ`` with per-feature statistics."""

    with_mean: bool = True
    with_std: bool = True
    eps: float = 1e-8
    mean_: np.ndarray | None = field(default=None, repr=False)
    scale_: np.ndarray | None = field(default=None, repr=False)

    def fit(self, X: np.ndarray) -> StandardScaler:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        self.mean_ = X_arr.mean(axis=0) if self.with_mean else np.zeros(X_arr.shape[1])
        std = X_arr.std(axis=0) if self.with_std else np.ones(X_arr.shape[1])
        self.scale_ = np.where(std < self.eps, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise DataError("call fit before transform")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.shape[1] != self.mean_.size:
            raise DataError(f"expected {self.mean_.size} features, got {X_arr.shape[1]}")
        return (X_arr - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise DataError("call fit before inverse_transform")
        return np.asarray(X, dtype=float) * self.scale_ + self.mean_


@dataclass(slots=True)
class MinMaxScaler:
    """Affine rescaling to ``[feature_range[0], feature_range[1]]``."""

    feature_range: tuple[float, float] = (0.0, 1.0)
    data_min_: np.ndarray | None = field(default=None, repr=False)
    data_range_: np.ndarray | None = field(default=None, repr=False)

    def fit(self, X: np.ndarray) -> MinMaxScaler:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        self.data_min_ = X_arr.min(axis=0)
        spread = X_arr.max(axis=0) - self.data_min_
        self.data_range_ = np.where(spread == 0, 1.0, spread)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.data_min_ is None or self.data_range_ is None:
            raise DataError("call fit before transform")
        low, high = self.feature_range
        X_arr = np.asarray(X, dtype=float)
        scaled = (X_arr - self.data_min_) / self.data_range_
        return scaled * (high - low) + low

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


@dataclass(slots=True)
class OneHotEncoder:
    """One-hot encode integer class labels into a ``(n, k)`` matrix."""

    classes_: np.ndarray | None = field(default=None, repr=False)

    def fit(self, y: np.ndarray) -> OneHotEncoder:
        self.classes_ = np.unique(np.asarray(y))
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise DataError("call fit before transform")
        y_arr = np.asarray(y)
        index = np.searchsorted(self.classes_, y_arr)
        if np.any(index >= self.classes_.size) or np.any(self.classes_[index] != y_arr):
            raise DataError("transform received unseen classes")
        out = np.zeros((y_arr.size, self.classes_.size))
        out[np.arange(y_arr.size), index] = 1.0
        return out

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        return self.fit(y).transform(y)

    def inverse_transform(self, encoded: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise DataError("call fit before inverse_transform")
        return self.classes_[np.argmax(np.asarray(encoded), axis=1)]


class Pipeline:
    """Apply a sequence of transformers to a :class:`Dataset`."""

    def __init__(self, *steps) -> None:
        self.steps = list(steps)

    def fit(self, dataset: Dataset) -> Pipeline:
        for step in self.steps:
            dataset = step.fit(dataset)
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        for step in self.steps:
            dataset = step.transform(dataset)
        return dataset
