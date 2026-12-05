"""Linear regression: closed form and gradient descent, side by side.

The model is ``ŷ = Xw + b``; the loss is mean squared error

    L(w, b) = (1/n) Σ_i (x_iᵀw + b − y_i)²

with gradients

    ∂L/∂w = (2/n) Xᵀ(Xw + b − y)
    ∂L/∂b = (2/n) Σ_i (x_iᵀw + b − y_i).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...exceptions import DataError, NumericalError
from ..base import BaseModel, RegressorMixin

__all__ = ["LinearRegression", "RegressionHistory"]


@dataclass(slots=True)
class RegressionHistory:
    losses: list[float] = field(default_factory=list)
    weight_norms: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, list[float]]:
        return {"loss": self.losses, "weight_norm": self.weight_norms}


class LinearRegression(BaseModel, RegressorMixin):
    """Ordinary least squares with optional L2 penalty.

    Parameters
    ----------
    fit_intercept:
        Include a bias term.
    l2:
        Ridge penalty ``λ‖w‖²`` added to the loss (the bias is not penalised).
    method:
        ``"closed_form"`` for the normal-equation solution, ``"gd"`` for
        gradient descent with recorded history.
    learning_rate, epochs:
        Used only by ``method="gd"``.
    """

    name = "linear_regression"

    def __init__(
        self,
        fit_intercept: bool = True,
        l2: float = 0.0,
        method: str = "closed_form",
        learning_rate: float = 0.05,
        epochs: int = 500,
    ) -> None:
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        if method not in {"closed_form", "gd"}:
            raise ValueError("method must be 'closed_form' or 'gd'")
        self.fit_intercept = fit_intercept
        self.l2 = float(l2)
        self.method = method
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.history_: RegressionHistory | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegression:
        X_arr = self._check_X(X)
        y_arr = np.asarray(y, dtype=float).ravel()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different numbers of rows")
        if X_arr.shape[1] == 0:
            raise DataError("X has no features")

        if self.method == "closed_form":
            self._fit_closed_form(X_arr, y_arr)
        else:
            self._fit_gd(X_arr, y_arr)
        return self

    def _fit_closed_form(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.fit_intercept:
            design = np.column_stack([np.ones(X.shape[0]), X])
            penalty = np.eye(design.shape[1]) * self.l2
            penalty[0, 0] = 0.0  # never penalise the intercept
        else:
            design = X
            penalty = np.eye(design.shape[1]) * self.l2
        gram = design.T @ design + penalty
        rhs = design.T @ y
        try:
            coefficients = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError as exc:
            raise NumericalError(
                "normal equations are singular; add l2 regularisation or remove collinear features"
            ) from exc
        if not np.all(np.isfinite(coefficients)):
            raise NumericalError("closed-form solution produced non-finite weights")
        if self.fit_intercept:
            self.bias_ = float(coefficients[0])
            self.weights_ = coefficients[1:]
        else:
            self.bias_ = 0.0
            self.weights_ = coefficients

    def _fit_gd(self, X: np.ndarray, y: np.ndarray) -> None:
        n, d = X.shape
        weights = np.zeros(d)
        bias = 0.0
        history = RegressionHistory()
        for _ in range(self.epochs):
            predictions = X @ weights + (bias if self.fit_intercept else 0.0)
            residuals = predictions - y
            grad_w = (2.0 / n) * (X.T @ residuals) + 2.0 * self.l2 * weights
            grad_b = float((2.0 / n) * residuals.sum()) if self.fit_intercept else 0.0
            weights -= self.learning_rate * grad_w
            bias -= self.learning_rate * grad_b
            if not np.all(np.isfinite(weights)):
                raise NumericalError("gradient descent diverged; reduce the learning rate")
            history.losses.append(float(np.mean(residuals**2) + self.l2 * np.sum(weights**2)))
            history.weight_norms.append(float(np.linalg.norm(weights)))
        self.weights_ = weights
        self.bias_ = float(bias)
        self.history_ = history

    # -------------------------------------------------------------- predict
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise DataError("call fit before predict")
        X_arr = self._check_X(X)
        if X_arr.shape[1] != self.weights_.size:
            raise DataError(f"expected {self.weights_.size} features, got {X_arr.shape[1]}")
        return X_arr @ self.weights_ + self.bias_

    @staticmethod
    def _check_X(X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        return X_arr

    # ---------------------------------------------------------- inspection
    @property
    def coefficients(self) -> np.ndarray:
        if self.weights_ is None:
            raise DataError("model is not fitted")
        return (
            np.concatenate([[self.bias_], self.weights_]) if self.fit_intercept else self.weights_
        )

    def equation(self, feature_names: list[str] | None = None) -> str:
        """Human-readable fitted equation."""

        weights = self.weights_ if self.weights_ is not None else np.array([])
        names = feature_names or [f"x{i}" for i in range(len(weights))]
        terms = [f"{self.bias_:.4f}"]
        for name, weight in zip(names, weights, strict=False):
            terms.append(f"{'+' if weight >= 0 else '−'} {abs(weight):.4f}·{name}")
        return "ŷ = " + " ".join(terms)
