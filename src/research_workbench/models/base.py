"""Common estimator interface.

The workbench deliberately keeps this interface small: ``fit``, ``predict`` and
``score``.  Everything else is exposed explicitly so that intermediate values
(weights, losses, gradients) can be inspected.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseModel(ABC):
    """Base class for from-scratch estimators."""

    name = "model"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> BaseModel:
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        raise NotImplementedError(f"{type(self).__name__} does not define score()")

    def get_params(self) -> dict[str, Any]:
        """Return constructor parameters as recorded by :class:`inspect`."""

        signature = inspect.signature(type(self).__init__)
        return {
            name: getattr(self, name)
            for name in signature.parameters
            if name != "self" and hasattr(self, name)
        }

    @property
    def n_parameters(self) -> int:
        total = 0
        for value in vars(self).values():
            if isinstance(value, np.ndarray) and value.dtype.kind in "fiu":
                total += int(value.size)
        return total


class RegressorMixin:
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        from ..evaluation.regression import r2_score

        return r2_score(y, self.predict(X))


class ClassifierMixin:
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        from ..evaluation.classification import accuracy_score

        return accuracy_score(y, self.predict(X))


class ClusterMixin:
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def score(self, X: np.ndarray, y: np.ndarray | None = None) -> float:
        from ..evaluation.clustering import silhouette_score

        labels = self.predict(X)
        if np.unique(labels).size < 2:
            return float("nan")
        return silhouette_score(np.asarray(X, dtype=float), labels)
