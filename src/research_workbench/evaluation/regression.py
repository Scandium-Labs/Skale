"""Regression metrics and residual diagnostics."""

from __future__ import annotations

import numpy as np

__all__ = [
    "mean_absolute_error",
    "mean_squared_error",
    "root_mean_squared_error",
    "r2_score",
    "median_absolute_error",
    "mean_absolute_percentage_error",
    "explained_variance_score",
    "residual_summary",
]


def _check(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(y_true, dtype=float).ravel()
    b = np.asarray(y_pred, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise ValueError("empty arrays")
    if not np.all(np.isfinite(a)):
        raise ValueError("y_true contains NaN or infinity")
    if not np.all(np.isfinite(b)):
        raise ValueError("y_pred contains NaN or infinity")
    return a, b


def mean_absolute_error(y_true, y_pred) -> float:
    a, b = _check(y_true, y_pred)
    return float(np.mean(np.abs(a - b)))


def mean_squared_error(y_true, y_pred) -> float:
    a, b = _check(y_true, y_pred)
    return float(np.mean((a - b) ** 2))


def root_mean_squared_error(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def r2_score(y_true, y_pred) -> float:
    """``1 − SS_res / SS_tot``; returns 0.0 for constant targets."""

    a, b = _check(y_true, y_pred)
    ss_res = float(np.sum((a - b) ** 2))
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def median_absolute_error(y_true, y_pred) -> float:
    a, b = _check(y_true, y_pred)
    return float(np.median(np.abs(a - b)))


def mean_absolute_percentage_error(y_true, y_pred, eps: float = 1e-8) -> float:
    """MAPE with an explicit epsilon.

    Percentage errors are undefined at zero targets.  Rather than silently
    dropping those rows, the denominator is floored at ``eps`` and the fraction
    of affected rows is available from :func:`residual_summary`.
    """

    a, b = _check(y_true, y_pred)
    return float(np.mean(np.abs((a - b) / np.maximum(np.abs(a), eps))))


def explained_variance_score(y_true, y_pred) -> float:
    a, b = _check(y_true, y_pred)
    variance = float(np.var(a))
    if variance == 0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(1.0 - np.var(a - b) / variance)


def residual_summary(y_true, y_pred) -> dict[str, float]:
    """Bias, spread and tail behaviour of residuals ``e = y − ŷ``."""

    a, b = _check(y_true, y_pred)
    residuals = a - b
    near_zero = float(np.mean(np.abs(a) < 1e-8))
    return {
        "mean_residual": float(np.mean(residuals)),
        "std_residual": float(np.std(residuals, ddof=1)) if residuals.size > 1 else 0.0,
        "median_residual": float(np.median(residuals)),
        "skew": float(_skew(residuals)) if residuals.size > 2 else 0.0,
        "q05": float(np.quantile(residuals, 0.05)),
        "q95": float(np.quantile(residuals, 0.95)),
        "fraction_zero_targets": near_zero,
        "mae": mean_absolute_error(a, b),
        "mse": mean_squared_error(a, b),
    }


def _skew(values: np.ndarray) -> float:
    mean = values.mean()
    std = values.std()
    if std == 0:
        return 0.0
    return float(np.mean(((values - mean) / std) ** 3))
