"""Probability distributions, expectation and Bayesian reasoning."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "normal_pdf",
    "normal_cdf",
    "binomial_pmf",
    "poisson_pmf",
    "uniform_pdf",
    "expectation",
    "variance",
    "bayes_theorem",
    "mle_bernoulli",
    "mle_gaussian",
    "sampling_distribution",
    "central_limit_demo",
]


def normal_pdf(x, mu: float = 0.0, sigma: float = 1.0):
    """Gaussian density ``N(μ, σ²)``."""

    if sigma <= 0:
        raise ValueError("sigma must be positive")
    x_arr = np.asarray(x, dtype=float)
    z = (x_arr - mu) / sigma
    result = np.exp(-0.5 * z * z) / (sigma * math.sqrt(2 * math.pi))
    return float(result) if np.isscalar(x) else result


def normal_cdf(x, mu: float = 0.0, sigma: float = 1.0):
    """Gaussian CDF via the error function (no SciPy dependency)."""

    if sigma <= 0:
        raise ValueError("sigma must be positive")
    x_arr = np.asarray(x, dtype=float)
    z = (x_arr - mu) / (sigma * math.sqrt(2.0))
    result = 0.5 * (1.0 + np.vectorize(math.erf)(z))
    return float(result) if np.isscalar(x) else result


def binomial_pmf(k: int | ArrayLike, n: int, p: float):
    """``P(X = k) = C(n, k) p^k (1−p)^{n−k}``."""

    if n < 0:
        raise ValueError("require 0 <= k <= n")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    k_array = np.asarray(k)
    if k_array.ndim > 0:
        if np.any(k_array < 0) or np.any(k_array > n):
            raise ValueError("require 0 <= k <= n")
        return np.array([binomial_pmf(int(ki), n, p) for ki in k_array.ravel().tolist()])
    k_int = int(k_array.item())
    if k_int < 0 or k_int > n:
        raise ValueError("require 0 <= k <= n")
    return math.comb(n, k_int) * (p**k_int) * ((1 - p) ** (n - k_int))


def poisson_pmf(k: int | ArrayLike, lam: float):
    """``P(X = k) = λ^k e^{−λ} / k!``."""

    if lam <= 0:
        raise ValueError("lambda must be positive")
    k_array = np.asarray(k)
    if k_array.ndim > 0:
        return np.array([poisson_pmf(int(ki), lam) for ki in k_array.ravel().tolist()])
    k_int = int(k_array.item())
    if k_int < 0:
        raise ValueError("k must be non-negative")
    return math.exp(-lam) * lam**k_int / math.factorial(k_int)


def uniform_pdf(x, low: float = 0.0, high: float = 1.0):
    if high <= low:
        raise ValueError("high must exceed low")
    x_arr = np.asarray(x, dtype=float)
    result = np.where((x_arr >= low) & (x_arr <= high), 1.0 / (high - low), 0.0)
    return float(result) if np.isscalar(x) else result


def expectation(values: ArrayLike, probabilities: ArrayLike | None = None) -> float:
    """``E[X] = Σ x_i p_i`` (uniform probabilities by default)."""

    x = np.asarray(values, dtype=float)
    if probabilities is None:
        return float(np.mean(x))
    p = np.asarray(probabilities, dtype=float)
    if x.shape != p.shape:
        raise ValueError("values and probabilities must have the same shape")
    if not np.isclose(p.sum(), 1.0, atol=1e-8):
        raise ValueError(f"probabilities must sum to 1, got {p.sum():.6f}")
    return float(np.sum(x * p))


def variance(values: ArrayLike, probabilities: ArrayLike | None = None) -> float:
    """``Var(X) = E[(X − E[X])²]``."""

    x = np.asarray(values, dtype=float)
    mean = expectation(x, probabilities)
    return expectation((x - mean) ** 2, probabilities)


def bayes_theorem(
    prior: float,
    likelihood: float,
    evidence: float,
) -> float:
    """Posterior ``P(H|E) = P(E|H) P(H) / P(E)``."""

    if evidence <= 0:
        raise ValueError("evidence must be positive")
    return float(prior * likelihood / evidence)


def mle_bernoulli(samples: ArrayLike) -> float:
    """Maximum-likelihood Bernoulli parameter is the sample mean."""

    data = np.asarray(samples, dtype=float)
    if data.size == 0:
        raise ValueError("need at least one sample")
    if not np.all((data == 0) | (data == 1)):
        raise ValueError("Bernoulli samples must be 0 or 1")
    return float(np.mean(data))


def mle_gaussian(samples: ArrayLike) -> dict[str, float]:
    """Closed-form Gaussian MLE; note the ``1/n`` variance denominator."""

    data = np.asarray(samples, dtype=float)
    if data.size == 0:
        raise ValueError("need at least one sample")
    return {"mean": float(np.mean(data)), "variance": float(np.mean((data - data.mean()) ** 2))}


@dataclass(slots=True)
class SamplingResult:
    means: np.ndarray
    standard_error: float
    theoretical_standard_error: float


def sampling_distribution(
    population: ArrayLike,
    sample_size: int,
    repetitions: int = 1000,
    seed: int | None = None,
) -> SamplingResult:
    """Empirical distribution of the sample mean."""

    rng = np.random.default_rng(seed)
    data = np.asarray(population, dtype=float)
    if data.size == 0:
        raise ValueError("population is empty")
    if sample_size < 1 or sample_size > data.size:
        raise ValueError("sample_size must be in [1, len(population)]")
    means = np.array(
        [rng.choice(data, size=sample_size, replace=True).mean() for _ in range(repetitions)]
    )
    theoretical = float(np.std(data, ddof=1) / math.sqrt(sample_size))
    return SamplingResult(means, float(np.std(means, ddof=1)), theoretical)


def central_limit_demo(
    distribution: str = "uniform",
    sample_size: int = 30,
    repetitions: int = 2000,
    seed: int | None = None,
) -> SamplingResult:
    """Sample means from a non-normal population to demonstrate the CLT."""

    rng = np.random.default_rng(seed)
    population: np.ndarray
    if distribution == "uniform":
        population = rng.uniform(0.0, 1.0, size=100_000)
    elif distribution == "exponential":
        population = rng.exponential(scale=1.0, size=100_000)
    elif distribution == "bernoulli":
        population = rng.binomial(1, 0.3, size=100_000)
    else:
        raise ValueError(f"unknown distribution {distribution!r}")
    return sampling_distribution(population, sample_size, repetitions, seed)
