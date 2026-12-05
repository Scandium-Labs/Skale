"""Synthetic dataset generators used throughout examples and tests.

These are intentionally explicit rather than wrappers around scikit-learn: the
geometry is part of what the workbench teaches.
"""

from __future__ import annotations

import numpy as np

from .dataset import Dataset

__all__ = [
    "make_blobs",
    "make_moons",
    "make_circles",
    "make_regression",
    "make_xor",
    "make_imbalanced",
]


def make_blobs(
    n_samples: int = 300,
    n_features: int = 2,
    centers: int = 2,
    cluster_std: float = 1.0,
    center_box: tuple[float, float] = (-5.0, 5.0),
    seed: int | None = None,
) -> Dataset:
    """Isotropic Gaussian clusters with a class label per centre."""

    rng = np.random.default_rng(seed)
    if centers < 1:
        raise ValueError("centers must be >= 1")
    centers_arr = rng.uniform(center_box[0], center_box[1], size=(centers, n_features))
    labels = rng.integers(0, centers, size=n_samples)
    X = centers_arr[labels] + rng.normal(scale=cluster_std, size=(n_samples, n_features))
    return Dataset(
        X,
        labels,
        name=f"blobs({centers} centres)",
        metadata={"centers": centers_arr.tolist(), "cluster_std": cluster_std},
    )


def make_moons(n_samples: int = 300, noise: float = 0.1, seed: int | None = None) -> Dataset:
    """Two interleaving half-circles (non-linearly separable)."""

    rng = np.random.default_rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    theta_out = np.linspace(0, np.pi, n_out)
    theta_in = np.linspace(0, np.pi, n_in)
    outer = np.column_stack([np.cos(theta_out), np.sin(theta_out)])
    inner = np.column_stack([1 - np.cos(theta_in), 0.5 - np.sin(theta_in)])
    X = np.vstack([outer, inner]) + rng.normal(scale=noise, size=(n_samples, 2))
    y = np.hstack([np.zeros(n_out, dtype=int), np.ones(n_in, dtype=int)])
    return Dataset(X, y, name=f"moons(noise={noise})", metadata={"noise": noise})


def make_circles(
    n_samples: int = 300,
    noise: float = 0.05,
    factor: float = 0.5,
    seed: int | None = None,
) -> Dataset:
    """Concentric circles: an easy test for radial decision boundaries."""

    rng = np.random.default_rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    theta_out = np.linspace(0, 2 * np.pi, n_out, endpoint=False)
    theta_in = np.linspace(0, 2 * np.pi, n_in, endpoint=False)
    outer = np.column_stack([np.cos(theta_out), np.sin(theta_out)])
    inner = factor * np.column_stack([np.cos(theta_in), np.sin(theta_in)])
    X = np.vstack([outer, inner]) + rng.normal(scale=noise, size=(n_samples, 2))
    y = np.hstack([np.zeros(n_out, dtype=int), np.ones(n_in, dtype=int)])
    return Dataset(X, y, name=f"circles(factor={factor})", metadata={"factor": factor})


def make_regression(
    n_samples: int = 200,
    n_features: int = 1,
    noise: float = 0.1,
    coefficients: np.ndarray | None = None,
    bias: float = 0.0,
    seed: int | None = None,
) -> Dataset:
    """Linear target ``y = Xw + b + ε`` with known ground-truth weights."""

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    if coefficients is None:
        coefficients = rng.uniform(-2.0, 2.0, size=n_features)
    weights = np.asarray(coefficients, dtype=float)
    if weights.shape != (n_features,):
        raise ValueError(f"coefficients must have shape ({n_features},)")
    y = X @ weights + bias + rng.normal(scale=noise, size=n_samples)
    return Dataset(
        X,
        y,
        name=f"regression(n={n_samples}, d={n_features})",
        metadata={
            "true_coefficients": weights.tolist(),
            "true_bias": bias,
            "noise_std": noise,
        },
    )


def make_xor(n_samples: int = 400, noise: float = 0.05, seed: int | None = None) -> Dataset:
    """XOR patterns: not linearly separable, solvable by a small MLP."""

    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    X += rng.normal(scale=noise, size=X.shape)
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    return Dataset(X, y, name="xor", metadata={"noise": noise})


def make_imbalanced(
    n_samples: int = 1000,
    minority_fraction: float = 0.05,
    seed: int | None = None,
) -> Dataset:
    """Two Gaussian classes with a deliberately skewed prior."""

    rng = np.random.default_rng(seed)
    n_minority = max(2, int(n_samples * minority_fraction))
    n_majority = n_samples - n_minority
    majority = rng.normal(loc=(0.0, 0.0), scale=(1.0, 1.0), size=(n_majority, 2))
    minority = rng.normal(loc=(1.5, 1.5), scale=(0.8, 0.8), size=(n_minority, 2))
    X = np.vstack([majority, minority])
    y = np.hstack([np.zeros(n_majority, dtype=int), np.ones(n_minority, dtype=int)])
    order = rng.permutation(n_samples)
    return Dataset(
        X[order],
        y[order],
        name="imbalanced",
        metadata={"minority_fraction": n_minority / n_samples},
    )
