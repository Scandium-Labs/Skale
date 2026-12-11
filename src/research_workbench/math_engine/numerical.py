"""Numerical utilities: stability, finite differences, roots and integration.

These helpers are deliberately small and inspectable.  Every routine documents
its numerical assumptions so that failures (NaN, overflow, ill-conditioning) can
be traced back to a mathematical cause rather than hidden library behaviour.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..exceptions import NumericalError

__all__ = [
    "EPS",
    "float_info",
    "stable_sigmoid",
    "logsumexp",
    "softmax",
    "finite_difference",
    "central_difference",
    "gradient",
    "jacobian",
    "hessian",
    "trapezoid",
    "simpson",
    "bisection",
    "newton_root",
    "condition_number",
    "check_finite",
]

EPS = np.finfo(float).eps


def float_info() -> dict[str, float]:
    """Inspect machine precision and safe ranges for ``float64``."""

    info = np.finfo(np.float64)
    return {
        "eps": float(info.eps),
        "tiny": float(info.tiny),
        "max": float(info.max),
        "resolution": float(info.resolution),
        "decimal_digits": float(info.precision),
    }


def check_finite(*arrays: np.ndarray, name: str = "array") -> None:
    for array in arrays:
        if not np.all(np.isfinite(array)):
            raise NumericalError(f"{name} contains NaN or infinite values")


def stable_sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic function.

    ``σ(x) = 1 / (1 + e^{-x})`` overflows naively for large negative ``x``.  The
    branch below never exponentiates a positive number above zero.
    """

    x_arr = np.asarray(x, dtype=float)
    out = np.empty_like(x_arr)
    positive = x_arr >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x_arr[positive]))
    exp_x = np.exp(x_arr[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    if np.isscalar(x):
        return float(out)
    return out


def logsumexp(x: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray:
    """``log Σ exp(x)`` computed without overflow."""

    x_arr = np.asarray(x, dtype=float)
    x_max = np.max(x_arr, axis=axis, keepdims=True)
    x_max = np.where(np.isfinite(x_max), x_max, 0.0)
    shifted = x_arr - x_max
    result = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True)) + x_max
    if not keepdims:
        result = np.squeeze(result, axis=axis) if axis is not None else result.reshape(())
    return result


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along ``axis``."""

    x_arr = np.asarray(x, dtype=float)
    shifted = x_arr - np.max(x_arr, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def central_difference(
    function: Callable[[float], float],
    x: float,
    h: float = 1e-6,
) -> float:
    """Two-point central estimate ``(f(x+h) − f(x−h)) / 2h``.

    Error is ``O(h²)``; for very small ``h`` floating-point cancellation
    dominates.  ``~1e-6`` is a reasonable default for ``float64``.
    """

    if h <= 0:
        raise ValueError("h must be positive")
    return float((function(x + h) - function(x - h)) / (2.0 * h))


def finite_difference(
    function: Callable[[float], float],
    x: float,
    h: float = 1e-6,
    method: str = "central",
) -> float:
    """Finite-difference derivative with selectable stencil."""

    if h <= 0:
        raise ValueError("h must be positive")
    if method == "forward":
        return float((function(x + h) - function(x)) / h)
    if method == "backward":
        return float((function(x) - function(x - h)) / h)
    if method == "central":
        return central_difference(function, x, h)
    raise ValueError(f"unknown method {method!r}")


def gradient(
    function: Callable[[np.ndarray], float],
    x: np.ndarray,
    h: float = 1e-6,
) -> np.ndarray:
    """Central-difference gradient of a scalar-valued function."""

    x_arr = np.asarray(x, dtype=float).copy()
    grad = np.zeros_like(x_arr)
    for index in np.ndindex(x_arr.shape):
        original = x_arr[index]
        x_arr[index] = original + h
        plus = function(x_arr)
        x_arr[index] = original - h
        minus = function(x_arr)
        x_arr[index] = original
        grad[index] = (plus - minus) / (2.0 * h)
    return grad


def jacobian(
    function: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    h: float = 1e-6,
) -> np.ndarray:
    """Jacobian of a vector-valued function: ``J[i, j] = ∂f_i / ∂x_j``."""

    x_arr = np.asarray(x, dtype=float).copy()
    base = np.asarray(function(x_arr), dtype=float).ravel()
    jac = np.zeros((base.size, x_arr.size))
    for flat_index in range(x_arr.size):
        original = x_arr.flat[flat_index]
        x_arr.flat[flat_index] = original + h
        plus = np.asarray(function(x_arr), dtype=float).ravel()
        x_arr.flat[flat_index] = original - h
        minus = np.asarray(function(x_arr), dtype=float).ravel()
        x_arr.flat[flat_index] = original
        jac[:, flat_index] = (plus - minus) / (2.0 * h)
    return jac


def hessian(
    function: Callable[[np.ndarray], float],
    x: np.ndarray,
    h: float = 1e-4,
) -> np.ndarray:
    """Central-difference Hessian (``O(h²)`` truncation, ``O(h²)`` stability)."""

    x_arr = np.asarray(x, dtype=float)
    n = x_arr.size
    hess = np.zeros((n, n))
    f0 = function(x_arr)
    for i in range(n):
        for j in range(i, n):
            if i == j:
                plus = x_arr.copy()
                plus.flat[i] += h
                minus = x_arr.copy()
                minus.flat[i] -= h
                value = (function(plus) - 2.0 * f0 + function(minus)) / (h * h)
            else:
                pp = x_arr.copy()
                pp.flat[i] += h
                pp.flat[j] += h
                pm = x_arr.copy()
                pm.flat[i] += h
                pm.flat[j] -= h
                mp = x_arr.copy()
                mp.flat[i] -= h
                mp.flat[j] += h
                mm = x_arr.copy()
                mm.flat[i] -= h
                mm.flat[j] -= h
                value = (function(pp) - function(pm) - function(mp) + function(mm)) / (4 * h * h)
            hess[i, j] = value
            hess[j, i] = value
    return hess


def trapezoid(
    function: Callable[[float], float],
    a: float,
    b: float,
    n: int = 1000,
) -> float:
    """Composite trapezoidal integration."""

    if n < 1:
        raise ValueError("n must be >= 1")
    xs = np.linspace(a, b, n + 1)
    ys = np.array([function(float(x)) for x in xs])
    try:
        integrate = np.trapezoid
    except AttributeError:  # NumPy < 2.0
        integrate = np.trapz  # type: ignore[attr-defined]
    return float(integrate(ys, xs))


def simpson(
    function: Callable[[float], float],
    a: float,
    b: float,
    n: int = 1000,
) -> float:
    """Composite Simpson rule; ``n`` must be even."""

    if n < 2 or n % 2 != 0:
        raise ValueError("n must be an even integer >= 2")
    xs = np.linspace(a, b, n + 1)
    ys = np.array([function(float(x)) for x in xs])
    h = (b - a) / n
    return float(h / 3.0 * (ys[0] + ys[-1] + 4 * np.sum(ys[1:-1:2]) + 2 * np.sum(ys[2:-1:2])))


@dataclass(slots=True)
class RootResult:
    root: float
    iterations: int
    residual: float
    converged: bool


def bisection(
    function: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_iterations: int = 200,
) -> RootResult:
    """Bracketed root finding; requires ``f(a) * f(b) <= 0``."""

    fa, fb = function(a), function(b)
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    for iteration in range(1, max_iterations + 1):
        midpoint = 0.5 * (a + b)
        fm = function(midpoint)
        if abs(fm) < tol or 0.5 * (b - a) < tol:
            return RootResult(midpoint, iteration, abs(fm), True)
        if fa * fm < 0:
            b, fb = midpoint, fm
        else:
            a, fa = midpoint, fm
    midpoint = 0.5 * (a + b)
    return RootResult(midpoint, max_iterations, abs(function(midpoint)), False)


def newton_root(
    function: Callable[[float], float],
    derivative: Callable[[float], float],
    x0: float,
    tol: float = 1e-10,
    max_iterations: int = 100,
) -> RootResult:
    """Newton–Raphson root finding with a zero-derivative guard."""

    x = float(x0)
    for iteration in range(1, max_iterations + 1):
        fx = function(x)
        if abs(fx) < tol:
            return RootResult(x, iteration, abs(fx), True)
        dfx = derivative(x)
        if dfx == 0 or not np.isfinite(dfx):
            raise NumericalError(f"zero or non-finite derivative at x={x}")
        x = x - fx / dfx
        if not np.isfinite(x):
            raise NumericalError("iteration diverged")
    return RootResult(x, max_iterations, abs(function(x)), False)


def condition_number(matrix: np.ndarray) -> float:
    """Ratio of largest to smallest singular value.

    Large values indicate that solving ``Ax = b`` will amplify input errors.
    """

    singular_values = np.linalg.svd(np.asarray(matrix, dtype=float), compute_uv=False)
    if singular_values.size == 0:
        raise ValueError("empty matrix")
    smallest = singular_values[-1]
    if smallest == 0:
        return float("inf")
    return float(singular_values[0] / smallest)
