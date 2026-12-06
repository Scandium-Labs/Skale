"""Linear support vector classifier.

Scope: a binary, linear, L2-regularised hinge-loss SVM trained with full-batch
subgradient descent.  Kernel SVM, multiclass SVC and SVR are intentionally not
implemented yet; the class name and documentation make that scope explicit.

Objective for labels ``y ∈ {-1, +1}``::

    (1/2) ||w||² + C * (1/n) Σ max(0, 1 - y_i (w·x_i + b))
"""

from __future__ import annotations

import numpy as np

from ..exceptions import DataError
from .base import BaseModel, ClassifierMixin

__all__ = ["LinearSVC"]


class LinearSVC(ClassifierMixin, BaseModel):
    """Binary linear SVM with hinge loss and L2 regularisation."""

    name = "linear_svc"

    def __init__(
        self,
        C: float = 1.0,
        learning_rate: float = 0.1,
        epochs: int = 1000,
        fit_intercept: bool = True,
        seed: int | None = None,
    ) -> None:
        if C <= 0:
            raise ValueError("C must be positive")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        self.C = float(C)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.fit_intercept = bool(fit_intercept)
        self.seed = seed
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.classes_: np.ndarray | None = None
        self.loss_history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearSVC:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        y_arr = np.asarray(y).ravel()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different numbers of rows")
        self.classes_ = np.unique(y_arr)
        if self.classes_.size != 2:
            raise DataError("LinearSVC supports exactly two classes")
        targets = np.where(y_arr == self.classes_[1], 1.0, -1.0)
        n_samples, n_features = X_arr.shape
        weights = np.zeros(n_features)
        bias = 0.0
        self.loss_history_ = []
        for epoch in range(self.epochs):
            margins = targets * (X_arr @ weights + (bias if self.fit_intercept else 0.0))
            active = margins < 1.0
            violation = np.maximum(0.0, 1.0 - margins)
            loss = 0.5 * float(np.dot(weights, weights)) + self.C * float(np.mean(violation))
            self.loss_history_.append(loss)
            if not np.any(active):
                break
            grad_weights = weights - (self.C / n_samples) * (
                X_arr[active] * targets[active, None]
            ).sum(axis=0)
            weights -= self.learning_rate * grad_weights
            if self.fit_intercept:
                grad_bias = -(self.C / n_samples) * targets[active].sum()
                bias -= self.learning_rate * grad_bias
            if epoch % 100 == 0 and not np.isfinite(loss):
                raise FloatingPointError("LinearSVC diverged; reduce learning_rate")
        self.coef_ = weights
        self.intercept_ = float(bias)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise DataError("call fit before predict")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if X_arr.shape[1] != self.coef_.size:
            raise DataError(f"expected {self.coef_.size} features, got {X_arr.shape[1]}")
        return X_arr @ self.coef_ + self.intercept_

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise DataError("call fit before predict")
        scores = self.decision_function(X)
        return np.where(scores >= 0, self.classes_[1], self.classes_[0])
