"""Robustness checks for small models and datasets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["RobustnessResult", "noise_robustness"]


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
    )
