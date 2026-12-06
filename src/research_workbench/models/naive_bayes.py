"""Gaussian Naive Bayes.

Assumes features are conditionally independent given the class and Gaussian
within each class.  The variance floor is explicit because a zero variance makes
the likelihood degenerate.
"""

from __future__ import annotations

import numpy as np

from ..exceptions import DataError
from .base import BaseModel, ClassifierMixin

__all__ = ["GaussianNB"]


class GaussianNB(ClassifierMixin, BaseModel):
    name = "gaussian_nb"

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        if var_smoothing < 0:
            raise ValueError("var_smoothing must be non-negative")
        self.var_smoothing = float(var_smoothing)
        self.classes_: np.ndarray | None = None
        self.priors_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.variances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> GaussianNB:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        y_arr = np.asarray(y).ravel()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different numbers of rows")
        self.classes_ = np.unique(y_arr)
        if self.classes_.size < 2:
            raise DataError("classification requires at least two classes")
        n_features = X_arr.shape[1]
        self.priors_ = np.zeros(self.classes_.size)
        self.means_ = np.zeros((self.classes_.size, n_features))
        self.variances_ = np.zeros((self.classes_.size, n_features))
        global_variance = float(np.var(X_arr, axis=0).max())
        epsilon = self.var_smoothing * max(global_variance, 1e-12)
        for index, label in enumerate(self.classes_):
            members = X_arr[y_arr == label]
            self.priors_[index] = members.shape[0] / X_arr.shape[0]
            self.means_[index] = members.mean(axis=0)
            variance = members.var(axis=0)
            self.variances_[index] = np.maximum(variance, epsilon)
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None or self.means_ is None or self.variances_ is None:
            raise DataError("call fit before predict")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        scores = np.empty((X_arr.shape[0], self.classes_.size))
        for index in range(self.classes_.size):
            mean = self.means_[index]
            variance = self.variances_[index]
            log_likelihood = -0.5 * np.sum(
                np.log(2.0 * np.pi * variance) + (X_arr - mean) ** 2 / variance,
                axis=1,
            )
            scores[:, index] = np.log(self.priors_[index]) + log_likelihood  # type: ignore[index]
        return scores

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self._joint_log_likelihood(X)
        maximum = scores.max(axis=1, keepdims=True)
        return scores - maximum - np.log(np.exp(scores - maximum).sum(axis=1, keepdims=True))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_probabilities = self.predict_log_proba(X)
        return np.exp(log_probabilities)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise DataError("call fit before predict")
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]
