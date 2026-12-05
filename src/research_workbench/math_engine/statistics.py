"""Descriptive statistics, confidence intervals and hypothesis tests.

SciPy is used when available for reference-quality p-values; otherwise the
normal approximation is used and the result records that fact.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "describe",
    "covariance",
    "correlation",
    "standard_error",
    "confidence_interval",
    "bootstrap_ci",
    "paired_t_test",
    "welch_t_test",
    "cohens_d",
]


def describe(values: Sequence[float]) -> dict[str, float]:
    """Descriptive statistics with the sample (``n−1``) standard deviation."""

    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("empty sample")
    return {
        "n": float(data.size),
        "mean": float(np.mean(data)),
        "std": float(np.std(data, ddof=1)) if data.size > 1 else 0.0,
        "variance": float(np.var(data, ddof=1)) if data.size > 1 else 0.0,
        "median": float(np.median(data)),
        "min": float(np.min(data)),
        "max": float(np.max(data)),
        "q25": float(np.quantile(data, 0.25)),
        "q75": float(np.quantile(data, 0.75)),
    }


def covariance(x: Sequence[float], y: Sequence[float]) -> float:
    """Sample covariance ``Cov(X, Y) = Σ(x−x̄)(y−ȳ)/(n−1)``."""

    x_arr, y_arr = np.asarray(x, float), np.asarray(y, float)
    if x_arr.shape != y_arr.shape:
        raise ValueError("x and y must have the same shape")
    if x_arr.size < 2:
        raise ValueError("need at least two observations")
    return float(np.cov(x_arr, y_arr, ddof=1)[0, 1])


def correlation(x: Sequence[float], y: Sequence[float], method: str = "pearson") -> float:
    """Pearson or Spearman correlation."""

    x_arr, y_arr = np.asarray(x, float), np.asarray(y, float)
    if x_arr.shape != y_arr.shape:
        raise ValueError("x and y must have the same shape")
    if method == "pearson":
        if x_arr.size < 2:
            raise ValueError("need at least two observations")
        sx, sy = np.std(x_arr, ddof=1), np.std(y_arr, ddof=1)
        if sx == 0 or sy == 0:
            return float("nan")
        return float(np.corrcoef(x_arr, y_arr)[0, 1])
    if method == "spearman":
        if x_arr.size < 2:
            raise ValueError("need at least two observations")
        rx = _rank(x_arr)
        ry = _rank(y_arr)
        return correlation(rx, ry, "pearson")
    raise ValueError(f"unknown method {method!r}")


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(values.size, dtype=float)
    ranks[order] = np.arange(values.size, dtype=float)
    # average ties
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    for group, count in enumerate(counts):
        if count > 1:
            mask = inverse == group
            ranks[mask] = ranks[mask].mean()
    return ranks


def standard_error(values: Sequence[float]) -> float:
    data = np.asarray(values, dtype=float)
    if data.size < 2:
        raise ValueError("need at least two observations")
    return float(np.std(data, ddof=1) / np.sqrt(data.size))


def confidence_interval(
    values: Sequence[float],
    confidence: float = 0.95,
) -> dict[str, float]:
    """Two-sided confidence interval for the mean.

    Uses the Student-t quantile when SciPy is installed and falls back to the
    normal quantile otherwise (recorded in ``method``).
    """

    data = np.asarray(values, dtype=float)
    if data.size < 2:
        raise ValueError("need at least two observations")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    mean = float(np.mean(data))
    se = standard_error(data)
    alpha = 1.0 - confidence
    try:
        from scipy import stats

        critical = float(stats.t.ppf(1.0 - alpha / 2.0, df=data.size - 1))
        method = "student-t"
    except Exception:  # pragma: no cover - scipy is a declared dependency
        critical = 1.959963984540054 if confidence == 0.95 else float("nan")
        method = "normal-approx"
    return {
        "mean": mean,
        "lower": mean - critical * se,
        "upper": mean + critical * se,
        "standard_error": se,
        "confidence": confidence,
        "critical": critical,
        "method": method,
    }


def bootstrap_ci(
    values: Sequence[float],
    statistic=None,
    confidence: float = 0.95,
    repetitions: int = 2000,
    seed: int | None = None,
) -> dict[str, float]:
    """Percentile bootstrap interval for an arbitrary statistic."""

    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("empty sample")
    statistic = statistic or np.mean
    rng = np.random.default_rng(seed)
    estimates = np.array(
        [statistic(rng.choice(data, size=data.size, replace=True)) for _ in range(repetitions)]
    )
    alpha = 1.0 - confidence
    return {
        "estimate": float(statistic(data)),
        "lower": float(np.quantile(estimates, alpha / 2)),
        "upper": float(np.quantile(estimates, 1 - alpha / 2)),
        "confidence": confidence,
    }


@dataclass(slots=True)
class TestResult:
    statistic: float
    p_value: float
    method: str
    significant_at_0_05: bool

    def summary(self) -> str:
        verdict = "significant" if self.significant_at_0_05 else "not significant"
        return f"{self.method}: t={self.statistic:.4f}, p={self.p_value:.4g} ({verdict})"


def paired_t_test(before: Sequence[float], after: Sequence[float]) -> TestResult:
    """Paired t-test on the differences (same units, same observations)."""

    a, b = np.asarray(before, float), np.asarray(after, float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same shape")
    if a.size < 2:
        raise ValueError("need at least two paired observations")
    differences = a - b
    if np.allclose(differences, 0.0):
        return TestResult(0.0, 1.0, "paired t-test", False)
    try:
        from scipy import stats

        result = stats.ttest_rel(a, b)
        return TestResult(
            float(result.statistic),
            float(result.pvalue),
            "paired t-test",
            bool(result.pvalue < 0.05),
        )
    except Exception:  # pragma: no cover
        mean = differences.mean()
        se = differences.std(ddof=1) / np.sqrt(differences.size)
        statistic = mean / se if se else 0.0
        p_value = float(2 * (1 - 0.5 * (1 + math.erf(abs(statistic) / np.sqrt(2)))))
        return TestResult(
            float(statistic), p_value, "paired t-test (normal approx)", p_value < 0.05
        )


def welch_t_test(a: Sequence[float], b: Sequence[float]) -> TestResult:
    """Welch's unequal-variance t-test for two independent samples."""

    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.size < 2 or y.size < 2:
        raise ValueError("need at least two observations per sample")
    try:
        from scipy import stats

        result = stats.ttest_ind(x, y, equal_var=False)
        return TestResult(
            float(result.statistic),
            float(result.pvalue),
            "Welch t-test",
            bool(result.pvalue < 0.05),
        )
    except Exception:  # pragma: no cover
        vx, vy = x.var(ddof=1), y.var(ddof=1)
        se = np.sqrt(vx / x.size + vy / y.size)
        statistic = (x.mean() - y.mean()) / se if se else 0.0
        return TestResult(float(statistic), float("nan"), "Welch t-test (p unavailable)", False)


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Standardised mean difference using pooled standard deviation."""

    x, y = np.asarray(a, float), np.asarray(b, float)
    nx, ny = x.size, y.size
    if nx < 2 or ny < 2:
        raise ValueError("need at least two observations per sample")
    pooled = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if pooled == 0:
        return 0.0
    return float((x.mean() - y.mean()) / pooled)
