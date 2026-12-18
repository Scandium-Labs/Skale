"""Principal Component Analysis via the singular value decomposition.

The fitted transform is ``Z = (X − μ) V_k`` where the columns of ``V_k`` are the
top-``k`` right singular vectors of the centred data matrix.  When features have
very different units, standardise first; PCA maximises variance, not importance.
"""

from __future__ import annotations

import numpy as np

from ...exceptions import DataError
from ..base import BaseModel

__all__ = ["PCA"]


class PCA(BaseModel):
    """Linear dimensionality reduction with variance diagnostics."""

    name = "pca"

    def __init__(self, n_components: int | None = None, whiten: bool = False) -> None:
        if n_components is not None and n_components < 1:
            raise ValueError("n_components must be >= 1")
        self.n_components = n_components
        self.whiten = whiten
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.singular_values_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> PCA:
        X_arr = self._check_X(X)
        n_samples, n_features = X_arr.shape
        k = self.n_components or n_features
        if k > min(n_samples, n_features):
            raise DataError(
                f"n_components={k} exceeds min(n_samples, n_features)={min(n_samples, n_features)}"
            )
        self.mean_ = X_arr.mean(axis=0)
        centered = X_arr - self.mean_
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        self.components_ = vt[:k]
        self.singular_values_ = singular_values[:k]
        variance = (singular_values**2) / max(1, n_samples - 1)
        self.explained_variance_ = variance[:k]
        total = variance.sum()
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total if total > 0 else np.zeros(k)
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        components = self.components_
        mean = self.mean_
        if components is None or mean is None:
            raise DataError("call fit before transform")
        X_arr = self._check_X(X)
        if X_arr.shape[1] != mean.size:
            raise DataError(f"expected {mean.size} features, got {X_arr.shape[1]}")
        scores = (X_arr - mean) @ components.T
        if self.whiten:
            variance = self.explained_variance_
            if variance is None:
                raise DataError("call fit before transform")
            scale = np.sqrt(np.maximum(variance, 1e-12))
            scores = scores / scale
        return scores

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        components = self.components_
        mean = self.mean_
        if components is None or mean is None:
            raise DataError("call fit before inverse_transform")
        Z_arr = np.asarray(Z, dtype=float)
        if Z_arr.ndim != 2 or Z_arr.shape[1] != components.shape[0]:
            raise DataError(f"expected shape (n, {components.shape[0]})")
        if self.whiten:
            variance = self.explained_variance_
            if variance is None:
                raise DataError("call fit before transform")
            scale = np.sqrt(np.maximum(variance, 1e-12))
            Z_arr = Z_arr * scale
        return Z_arr @ components + mean

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Alias for :meth:`transform` (keeps the estimator contract)."""

        return self.transform(X)

    @property
    def cumulative_variance_ratio(self) -> np.ndarray:
        if self.explained_variance_ratio_ is None:
            raise DataError("call fit first")
        return np.cumsum(self.explained_variance_ratio_)

    @staticmethod
    def _check_X(X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        return X_arr
