"""K-nearest-neighbours classifiers and regressors."""

from __future__ import annotations

import numpy as np

from ..exceptions import DataError
from .base import BaseModel, ClassifierMixin, RegressorMixin

__all__ = ["KNeighborsClassifier", "KNeighborsRegressor"]


def _distances(X: np.ndarray, train: np.ndarray, metric: str, p: float) -> np.ndarray:
    difference = X[:, None, :] - train[None, :, :]
    if metric == "euclidean":
        return np.sqrt(np.sum(difference * difference, axis=2))
    if metric == "manhattan":
        return np.sum(np.abs(difference), axis=2)
    if metric == "minkowski":
        return np.sum(np.abs(difference) ** p, axis=2) ** (1.0 / p)
    raise ValueError("metric must be 'euclidean', 'manhattan' or 'minkowski'")


class _NeighborsBase(BaseModel):
    def __init__(
        self,
        n_neighbors: int = 5,
        metric: str = "euclidean",
        p: float = 3.0,
    ) -> None:
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1")
        self.n_neighbors = int(n_neighbors)
        self.metric = metric
        self.p = float(p)
        self.X_: np.ndarray | None = None
        self.y_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> _NeighborsBase:
        X_arr = self._check_X(X)
        y_arr = np.asarray(y)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different numbers of rows")
        if self.n_neighbors > X_arr.shape[0]:
            raise DataError(f"n_neighbors={self.n_neighbors} exceeds n_samples={X_arr.shape[0]}")
        self.X_ = X_arr.copy()
        self.y_ = y_arr.copy()
        return self

    def _neighbor_indices(self, X: np.ndarray) -> np.ndarray:
        if self.X_ is None:
            raise DataError("call fit before predict")
        distances = _distances(X, self.X_, self.metric, self.p)
        # Stable sort makes ties deterministic.
        return np.argsort(distances, axis=1, kind="stable")[:, : self.n_neighbors]

    @staticmethod
    def _check_X(X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        return X_arr

    @property
    def n_parameters(self) -> int:
        # KNN stores training data, not learned weights.
        return 0


class KNeighborsClassifier(ClassifierMixin, _NeighborsBase):
    """Majority vote over the nearest ``n_neighbors`` training points."""

    name = "knn_classifier"

    def __init__(self, n_neighbors: int = 5, metric: str = "euclidean", p: float = 3.0) -> None:
        super().__init__(n_neighbors=n_neighbors, metric=metric, p=p)
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNeighborsClassifier:
        super().fit(X, y)
        if self.y_ is None:
            raise DataError("fit did not store training targets")
        self.classes_ = np.unique(self.y_)
        if self.classes_.size < 2:
            raise DataError("classification requires at least two classes")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.y_ is None or self.classes_ is None:
            raise DataError("call fit before predict")
        X_arr = self._check_X(X)
        indices = self._neighbor_indices(X_arr)
        labels = self.y_[indices]
        probabilities = np.zeros((X_arr.shape[0], self.classes_.size))
        for row, row_labels in enumerate(labels):
            for class_index, label in enumerate(self.classes_):
                probabilities[row, class_index] = np.mean(row_labels == label)
        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        probabilities = self.predict_proba(X)
        classes = self.classes_
        if classes is None:
            raise DataError("call fit before predict")
        return classes[np.argmax(probabilities, axis=1)]


class KNeighborsRegressor(RegressorMixin, _NeighborsBase):
    """Mean target over the nearest ``n_neighbors`` training points."""

    name = "knn_regressor"

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNeighborsRegressor:
        super().fit(X, np.asarray(y, dtype=float).ravel())
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.y_ is None:
            raise DataError("call fit before predict")
        X_arr = self._check_X(X)
        indices = self._neighbor_indices(X_arr)
        return np.mean(self.y_[indices], axis=1)
