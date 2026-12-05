"""Single- and multi-variable calculus with numerical verification.

The :class:`Calculus` class is a thin, documented façade over the finite
difference routines.  Every result carries the point at which it was evaluated so
that visualisations and explanations can cite exact values.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import numerical

__all__ = [
    "DerivativeResult",
    "GradientResult",
    "HessianResult",
    "Calculus",
    "tangent_line",
    "numerical_gradient_check",
]


@dataclass(slots=True)
class DerivativeResult:
    point: float
    value: float
    method: str
    h: float

    def __float__(self) -> float:  # pragma: no cover - convenience
        return self.value

    def __repr__(self) -> str:
        return f"DerivativeResult(f'({self.point})={self.value:.6g}, method={self.method!r})"


@dataclass(slots=True)
class GradientResult:
    point: np.ndarray
    gradient: np.ndarray

    @property
    def magnitude(self) -> float:
        return float(np.linalg.norm(self.gradient))


@dataclass(slots=True)
class HessianResult:
    point: np.ndarray
    matrix: np.ndarray

    @property
    def eigenvalues(self) -> np.ndarray:
        return np.linalg.eigvalsh(self.matrix)

    def classify(self, tolerance: float = 1e-8) -> str:
        """Classify a critical point as minimum, maximum or saddle.

        Assumes the point is (approximately) critical; otherwise the label
        describes the local quadratic model, not the function.
        """

        eigenvalues = self.eigenvalues
        if np.all(eigenvalues > tolerance):
            return "local minimum"
        if np.all(eigenvalues < -tolerance):
            return "local maximum"
        if np.any(eigenvalues > tolerance) and np.any(eigenvalues < -tolerance):
            return "saddle point"
        return "degenerate"


class Calculus:
    """Numerical calculus façade.

    Parameters
    ----------
    h:
        Default finite-difference step.  ``1e-6`` balances truncation and
        round-off for ``float64`` scalar derivatives.
    """

    def __init__(self, h: float = 1e-6) -> None:
        if h <= 0:
            raise ValueError("h must be positive")
        self.h = float(h)

    def derivative(
        self,
        function: Callable[[float], float],
        point: float,
        h: float | None = None,
        method: str = "central",
    ) -> DerivativeResult:
        step = self.h if h is None else h
        value = numerical.finite_difference(function, float(point), step, method)
        return DerivativeResult(float(point), value, method, step)

    def second_derivative(
        self,
        function: Callable[[float], float],
        point: float,
        h: float = 1e-4,
    ) -> DerivativeResult:
        """``f''(x) ≈ (f(x+h) − 2f(x) + f(x−h)) / h²``."""

        x = float(point)
        value = (function(x + h) - 2.0 * function(x) + function(x - h)) / (h * h)
        return DerivativeResult(x, float(value), "second-central", h)

    def gradient(
        self,
        function: Callable[[np.ndarray], float],
        point: np.ndarray,
        h: float | None = None,
    ) -> GradientResult:
        step = self.h if h is None else h
        point_arr = np.asarray(point, dtype=float)
        return GradientResult(point_arr, numerical.gradient(function, point_arr, step))

    def jacobian(
        self,
        function: Callable[[np.ndarray], np.ndarray],
        point: np.ndarray,
        h: float | None = None,
    ) -> np.ndarray:
        step = self.h if h is None else h
        return numerical.jacobian(function, np.asarray(point, dtype=float), step)

    def hessian(
        self,
        function: Callable[[np.ndarray], float],
        point: np.ndarray,
        h: float = 1e-4,
    ) -> HessianResult:
        point_arr = np.asarray(point, dtype=float)
        return HessianResult(point_arr, numerical.hessian(function, point_arr, h))


def tangent_line(function: Callable[[float], float], point: float, h: float = 1e-6):
    """Return ``(slope, intercept)`` for the tangent at ``point``."""

    slope = numerical.central_difference(function, point, h)
    intercept = function(point) - slope * point
    return slope, intercept


def numerical_gradient_check(
    analytic: Callable[[np.ndarray], np.ndarray],
    numeric: Callable[[np.ndarray], np.ndarray],
    point: np.ndarray,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> dict[str, float | bool]:
    """Relative-error comparison between two gradient implementations.

    Returns the maximum absolute and relative error plus a pass flag.  The
    relative error is ``|a − n| / max(1e-8, |a| + |n|)`` to avoid division by
    zero on sparse gradients.
    """

    a = np.asarray(analytic(np.asarray(point, dtype=float)), dtype=float)
    n = np.asarray(numeric(np.asarray(point, dtype=float)), dtype=float)
    if a.shape != n.shape:
        raise ValueError(f"gradient shapes differ: {a.shape} vs {n.shape}")
    absolute = np.abs(a - n)
    relative = absolute / np.maximum(1e-8, np.abs(a) + np.abs(n))
    passed = bool(np.all(absolute <= atol + rtol * np.abs(n)))
    return {
        "max_absolute_error": float(np.max(absolute)) if absolute.size else 0.0,
        "max_relative_error": float(np.max(relative)) if relative.size else 0.0,
        "passed": passed,
    }
