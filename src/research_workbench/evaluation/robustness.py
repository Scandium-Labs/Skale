"""Robustness checks for small models and datasets."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "RobustnessResult",
    "ShiftResult",
    "noise_robustness",
    "missing_value_robustness",
    "distribution_shift_evaluation",
]


@dataclass(slots=True)
class RobustnessResult:
    metric: str
    clean: float
    perturbed_mean: float
    perturbed_std: float
    relative_drop: float
    noise_std: float
    n_repeats: int
    higher_is_better: bool
    perturbation: str = "gaussian_noise"
    details: dict = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"{self.metric}: clean={self.clean:.4f}, "
            f"noisy={self.perturbed_mean:.4f} ± {self.perturbed_std:.4f}, "
            f"relative drop={self.relative_drop:.2%}"
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "metric": self.metric,
            "clean": self.clean,
            "perturbed_mean": self.perturbed_mean,
            "perturbed_std": self.perturbed_std,
            "relative_drop": self.relative_drop,
            "noise_std": self.noise_std,
            "n_repeats": self.n_repeats,
            "higher_is_better": self.higher_is_better,
            "perturbation": self.perturbation,
            "details": dict(self.details),
        }


def noise_robustness(
    model,
    X: np.ndarray,
    y: np.ndarray,
    metric,
    noise_std: float = 0.1,
    n_repeats: int = 5,
    seed: int = 0,
    higher_is_better: bool = True,
) -> RobustnessResult:
    """Measure metric degradation under additive Gaussian feature noise.

    Standardise features first if noise_std is meant to be comparable across
    columns.  A single noise level is a screen, not a full robustness audit.
    """

    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    if X_arr.ndim != 2:
        raise ValueError("X must be 2-D")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    if noise_std < 0:
        raise ValueError("noise_std must be non-negative")
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    rng = np.random.default_rng(seed)
    clean = float(metric(y_arr, model.predict(X_arr)))
    scores = []
    for _ in range(n_repeats):
        noisy = X_arr + rng.normal(0.0, noise_std, size=X_arr.shape)
        scores.append(float(metric(y_arr, model.predict(noisy))))
    perturbed = np.asarray(scores)
    mean = float(np.mean(perturbed))
    std = float(np.std(perturbed, ddof=1)) if perturbed.size > 1 else 0.0
    drop = (clean - mean) if higher_is_better else (mean - clean)
    relative = drop / max(abs(clean), 1e-12)
    return RobustnessResult(
        metric=getattr(metric, "__name__", "metric"),
        clean=clean,
        perturbed_mean=mean,
        perturbed_std=std,
        relative_drop=float(relative),
        noise_std=float(noise_std),
        n_repeats=n_repeats,
        higher_is_better=higher_is_better,
        perturbation="gaussian_noise",
    )


def missing_value_robustness(
    model,
    X: np.ndarray,
    y: np.ndarray,
    metric,
    missing_fraction: float = 0.1,
    n_repeats: int = 3,
    seed: int = 0,
    higher_is_better: bool = True,
    fill_value: float = 0.0,
) -> RobustnessResult:
    """Randomly replace feature entries and measure metric degradation.

    ``fill_value=0`` is appropriate after standardisation; use a column mean for
    unscaled features.  This is a screen, not a missing-data strategy.
    """

    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    if X_arr.ndim != 2:
        raise ValueError("X must be 2-D")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    if not 0.0 <= missing_fraction < 1.0:
        raise ValueError("missing_fraction must be in [0, 1)")
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    rng = np.random.default_rng(seed)
    clean = float(metric(y_arr, model.predict(X_arr)))
    scores = []
    for _ in range(n_repeats):
        altered = X_arr.copy()
        mask = rng.random(altered.shape) < missing_fraction
        altered[mask] = fill_value
        scores.append(float(metric(y_arr, model.predict(altered))))
    perturbed = np.asarray(scores)
    mean = float(np.mean(perturbed))
    std = float(np.std(perturbed, ddof=1)) if perturbed.size > 1 else 0.0
    drop = (clean - mean) if higher_is_better else (mean - clean)
    return RobustnessResult(
        metric=getattr(metric, "__name__", "metric"),
        clean=clean,
        perturbed_mean=mean,
        perturbed_std=std,
        relative_drop=float(drop / max(abs(clean), 1e-12)),
        noise_std=0.0,
        n_repeats=n_repeats,
        higher_is_better=higher_is_better,
        perturbation="missing_values",
        details={"missing_fraction": missing_fraction, "fill_value": fill_value},
    )


@dataclass(slots=True)
class ShiftResult:
    metric: str
    reference: float
    shifted: float
    delta: float
    relative_change: float
    degradation: float
    higher_is_better: bool
    details: dict = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"{self.metric}: reference={self.reference:.4f}, "
            f"shifted={self.shifted:.4f}, delta={self.delta:+.4f}, "
            f"relative change={self.relative_change:+.2%}"
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "metric": self.metric,
            "reference": self.reference,
            "shifted": self.shifted,
            "delta": self.delta,
            "relative_change": self.relative_change,
            "degradation": self.degradation,
            "higher_is_better": self.higher_is_better,
            "details": dict(self.details),
        }


def distribution_shift_evaluation(
    model,
    X_reference: np.ndarray,
    y_reference: np.ndarray,
    X_shifted: np.ndarray,
    y_shifted: np.ndarray,
    metric,
    higher_is_better: bool = True,
    details: dict | None = None,
) -> ShiftResult:
    """Compare one model on reference and shifted samples.

    The shifted result is only meaningful if the shifted sample and metric are
    documented; this function does not infer the type or cause of the shift.
    """

    reference = float(
        metric(np.asarray(y_reference), model.predict(np.asarray(X_reference, dtype=float)))
    )
    shifted = float(
        metric(np.asarray(y_shifted), model.predict(np.asarray(X_shifted, dtype=float)))
    )
    delta = shifted - reference
    degradation = (reference - shifted) if higher_is_better else (shifted - reference)
    return ShiftResult(
        metric=getattr(metric, "__name__", "metric"),
        reference=reference,
        shifted=shifted,
        delta=float(delta),
        relative_change=float(delta / max(abs(reference), 1e-12)),
        degradation=float(degradation),
        higher_is_better=higher_is_better,
        details=dict(details or {}),
    )
