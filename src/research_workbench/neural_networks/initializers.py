"""Weight initialisation strategies.

Each initialiser takes a shape, fan-in and fan-out, and returns a NumPy array.
The variance formulas are the ones in Glorot & Bengio (2010) and He et al.
(2015):

    Xavier: Var(w) = 2 / (fan_in + fan_out)
    He:     Var(w) = 2 / fan_in
    LeCun:  Var(w) = 1 / fan_in
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = [
    "zeros",
    "ones",
    "normal",
    "uniform",
    "xavier_uniform",
    "xavier_normal",
    "he_uniform",
    "he_normal",
    "lecun_normal",
    "get_initializer",
    "INITIALIZERS",
]

Initializer = Callable[[tuple[int, ...], int, int, np.random.Generator], np.ndarray]


def zeros(shape, fan_in, fan_out, rng) -> np.ndarray:
    return np.zeros(shape)


def ones(shape, fan_in, fan_out, rng) -> np.ndarray:
    return np.ones(shape)


def normal(shape, fan_in, fan_out, rng) -> np.ndarray:
    return rng.normal(0.0, 1.0, size=shape)


def uniform(shape, fan_in, fan_out, rng) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=shape)


def xavier_uniform(shape, fan_in, fan_out, rng) -> np.ndarray:
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=shape)


def xavier_normal(shape, fan_in, fan_out, rng) -> np.ndarray:
    return rng.normal(0.0, np.sqrt(2.0 / (fan_in + fan_out)), size=shape)


def he_uniform(shape, fan_in, fan_out, rng) -> np.ndarray:
    limit = np.sqrt(6.0 / fan_in)
    return rng.uniform(-limit, limit, size=shape)


def he_normal(shape, fan_in, fan_out, rng) -> np.ndarray:
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=shape)


def lecun_normal(shape, fan_in, fan_out, rng) -> np.ndarray:
    return rng.normal(0.0, np.sqrt(1.0 / fan_in), size=shape)


INITIALIZERS: dict[str, Initializer] = {
    "zeros": zeros,
    "ones": ones,
    "normal": normal,
    "uniform": uniform,
    "xavier_uniform": xavier_uniform,
    "xavier_normal": xavier_normal,
    "he_uniform": he_uniform,
    "he_normal": he_normal,
    "lecun_normal": lecun_normal,
}


def get_initializer(name: str | Initializer) -> Initializer:
    if callable(name):
        return name
    try:
        return INITIALIZERS[name.lower()]
    except KeyError as exc:
        raise ValueError(
            f"unknown initializer {name!r}; choose from {sorted(INITIALIZERS)}"
        ) from exc
