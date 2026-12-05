"""Shared pytest fixtures and headless plotting configuration."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture()
def blobs_dataset():
    from research_workbench.data import make_blobs

    return make_blobs(n_samples=240, centers=2, cluster_std=1.0, seed=11)


@pytest.fixture()
def moons_dataset():
    from research_workbench.data import make_moons

    return make_moons(n_samples=300, noise=0.15, seed=5)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    try:
        import matplotlib.pyplot as plt

        plt.close("all")
    except Exception:
        pass
