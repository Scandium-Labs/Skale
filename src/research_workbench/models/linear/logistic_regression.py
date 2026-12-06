"""Binary logistic regression with numerically stable cross-entropy.

Model: ``p(y=1|x) = σ(xᵀw + b)``.

Loss: ``L = −(1/n) Σ [y log p + (1−y) log(1−p)] + (λ/2)‖w‖²``.

Gradient: ``∂L/∂w = (1/n) Xᵀ(p − y) + λw``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...exceptions import DataError, NumericalError
from ...math_engine.numerical import stable_sigmoid
from ..base import BaseModel, ClassifierMixin

__all__ = ["LogisticRegression", "LogisticHistory"]


@dataclass(slots=True)
class LogisticHistory:
    losses: list[float] = field(default_factory=list)
    accuracies: list[float] = field(default_factory=list)
    gradient_norms: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, list[float]]:
        return {
            "loss": self.losses,
            "accuracy": self.accuracies,
            "gradient_norm": self.gradient_norms,
        }


class LogisticRegression(ClassifierMixin, BaseModel):
    """Binary logistic regression fitted by full-batch gradient descent.

    Parameters
    ----------
    learning_rate:
        Step size for gradient descent.
    epochs:
        Number of full-batch updates.
    l2:
        L2 penalty on weights (bias excluded).
    fit_intercept:
        Learn a bias term.
    class_weight:
        ``None`` or ``"balanced"``.  Balanced weighting rescales each class's
        contribution by ``n / (2 · n_c)`` so that minority examples matter more.
    threshold:
        Decision threshold applied by :meth:`predict` (default ``0.5``).
    """

    name = "logistic_regression"

    def __init__(
        self,
        learning_rate: float = 0.1,
        epochs: int = 1000,
        l2: float = 0.0,
        fit_intercept: bool = True,
        class_weight: str | None = None,
        threshold: float = 0.5,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        if class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.l2 = float(l2)
        self.fit_intercept = fit_intercept
        self.class_weight = class_weight
        self.threshold = float(threshold)
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.classes_: np.ndarray | None = None
        self.history_: LogisticHistory | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegression:
        X_arr = self._check_X(X)
        y_arr = np.asarray(y).ravel()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different numbers of rows")
        self.classes_ = np.unique(y_arr)
        if self.classes_.size != 2:
            raise DataError(
                f"binary classification requires exactly 2 classes, got {self.classes_.size}"
            )
        y_binary = (y_arr == self.classes_[1]).astype(float)
        n, d = X_arr.shape
        weights = np.zeros(d)
        bias = 0.0
        sample_weight = self._sample_weights(y_binary)
        history = LogisticHistory()

        for _ in range(self.epochs):
            logits = X_arr @ weights + (bias if self.fit_intercept else 0.0)
            probabilities = stable_sigmoid(logits)
            # Clipping protects the logarithm if a probability rounds to 0 or 1.
            probabilities = np.clip(probabilities, 1e-12, 1 - 1e-12)
            loss = -np.mean(
                sample_weight
                * (y_binary * np.log(probabilities) + (1 - y_binary) * np.log(1 - probabilities))
            ) + 0.5 * self.l2 * float(np.dot(weights, weights))
            error = (probabilities - y_binary) * sample_weight
            grad_w = (X_arr.T @ error) / n + self.l2 * weights
            grad_b = float(error.sum() / n) if self.fit_intercept else 0.0
            weights -= self.learning_rate * grad_w
            bias -= self.learning_rate * grad_b
            if not np.all(np.isfinite(weights)):
                raise NumericalError("logistic regression diverged; reduce the learning rate")
            history.losses.append(float(loss))
            predictions = (probabilities >= 0.5).astype(float)
            history.accuracies.append(float(np.mean(predictions == y_binary)))
            history.gradient_norms.append(float(np.linalg.norm(grad_w)))

        self.weights_ = weights
        self.bias_ = float(bias)
        self.history_ = history
        return self

    def _sample_weights(self, y_binary: np.ndarray) -> np.ndarray:
        if self.class_weight != "balanced":
            return np.ones_like(y_binary)
        positives = y_binary.sum()
        negatives = y_binary.size - positives
        if positives == 0 or negatives == 0:
            return np.ones_like(y_binary)
        return np.where(
            y_binary == 1.0,
            y_binary.size / (2.0 * positives),
            y_binary.size / (2.0 * negatives),
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.decision_function(X)
        positive = stable_sigmoid(logits)
        return np.column_stack([1.0 - positive, positive])

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise DataError("call fit before predict")
        X_arr = self._check_X(X)
        if X_arr.shape[1] != self.weights_.size:
            raise DataError(f"expected {self.weights_.size} features, got {X_arr.shape[1]}")
        return X_arr @ self.weights_ + self.bias_

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise DataError("call fit before predict")
        probabilities = self.predict_proba(X)[:, 1]
        return np.where(probabilities >= self.threshold, self.classes_[1], self.classes_[0])

    @staticmethod
    def _check_X(X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        return X_arr

    @property
    def coefficients(self) -> np.ndarray:
        if self.weights_ is None:
            raise DataError("model is not fitted")
        return (
            np.concatenate([[self.bias_], self.weights_]) if self.fit_intercept else self.weights_
        )

    def equation(self, feature_names: list[str] | None = None) -> str:
        weights = self.weights_ if self.weights_ is not None else np.array([])
        names = feature_names or [f"x{i}" for i in range(len(weights))]
        terms = [f"{self.bias_:.4f}"]
        for name, weight in zip(names, weights, strict=False):
            terms.append(f"{'+' if weight >= 0 else '−'} {abs(weight):.4f}·{name}")
        return "logit(p) = " + " ".join(terms)
