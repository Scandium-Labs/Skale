"""Probability calibration metrics.

A classifier can be accurate and still be badly calibrated.  These routines
measure whether a predicted probability of, say, 0.8 corresponds to an 80%
empirical positive rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CalibrationCurve", "reliability_curve", "brier_score", "expected_calibration_error"]


@dataclass(slots=True)
class CalibrationCurve:
    bin_centers: np.ndarray
    fraction_positive: np.ndarray
    counts: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "bin_centers": self.bin_centers.tolist(),
            "fraction_positive": self.fraction_positive.tolist(),
            "counts": self.counts.tolist(),
        }


def _validate_calibration(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    if a.shape != p.shape:
        raise ValueError("shape mismatch")
    if a.size == 0:
        raise ValueError("empty arrays")
    if not np.all(np.isfinite(a)):
        raise ValueError("y_true contains NaN or infinity")
    if not np.all(np.isfinite(p)):
        raise ValueError("probability values must be finite")
    if p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("probability values must be within [0, 1]")
    return a, p


def reliability_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> CalibrationCurve:
    """Bin predictions by confidence and measure the empirical positive rate."""

    a, p = _validate_calibration(y_true, y_prob)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    centers, fractions, counts = [], [], []
    for index in range(n_bins):
        mask = indices == index
        count = int(mask.sum())
        if count == 0:
            continue
        centers.append(float(p[mask].mean()))
        fractions.append(float(a[mask].mean()))
        counts.append(count)
    return CalibrationCurve(np.array(centers), np.array(fractions), np.array(counts))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error of probabilities (lower is better)."""

    a, p = _validate_calibration(y_true, y_prob)
    return float(np.mean((p - a) ** 2))


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Weighted mean ``|confidence − accuracy|`` across bins."""

    curve = reliability_curve(y_true, y_prob, n_bins)
    if curve.counts.sum() == 0:
        return float("nan")
    weights = curve.counts / curve.counts.sum()
    gaps = np.abs(curve.bin_centers - curve.fraction_positive)
    return float(np.sum(weights * gaps))


def maximum_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    curve = reliability_curve(y_true, y_prob, n_bins)
    if curve.counts.size == 0:
        return float("nan")
    return float(np.max(np.abs(curve.bin_centers - curve.fraction_positive)))
