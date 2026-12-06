"""Hyperparameter search tests."""

from __future__ import annotations

import pytest

from research_workbench.data import make_blobs
from research_workbench.experiments import SearchResult, grid_search, random_search
from research_workbench.models import KNeighborsClassifier


def factory(n_neighbors: int):
    return KNeighborsClassifier(n_neighbors=n_neighbors)


def test_grid_search_returns_best_configuration():
    dataset = make_blobs(n_samples=120, centers=2, seed=1)
    result = grid_search(
        factory,
        dataset.X,
        dataset.y,
        {"n_neighbors": [1, 3, 5, 9]},
        n_splits=3,
        seed=1,
    )
    assert isinstance(result, SearchResult)
    assert result.metric == "accuracy"
    assert result.higher_is_better is True
    assert result.best_score > 0.8
    assert result.best_params["n_neighbors"] in {1, 3, 5, 9}
    assert len(result.results) == 4
    assert "best params" in result.summary()
    assert result.to_dict()["schema_version"] == 1


def test_random_search_is_bounded_and_reproducible():
    dataset = make_blobs(n_samples=100, centers=2, seed=2)
    first = random_search(
        factory,
        dataset.X,
        dataset.y,
        {"n_neighbors": [1, 3, 5, 7, 9]},
        n_iter=3,
        n_splits=3,
        seed=2,
    )
    second = random_search(
        factory,
        dataset.X,
        dataset.y,
        {"n_neighbors": [1, 3, 5, 7, 9]},
        n_iter=3,
        n_splits=3,
        seed=2,
    )
    assert len(first.results) <= 3
    assert first.best_params == second.best_params


def test_search_validation():
    dataset = make_blobs(n_samples=50, centers=2, seed=3)
    with pytest.raises(ValueError):
        grid_search(factory, dataset.X, dataset.y, {})
    with pytest.raises(ValueError):
        grid_search(factory, dataset.X, dataset.y, {"n_neighbors": []})
    with pytest.raises(ValueError):
        random_search(factory, dataset.X, dataset.y, {"n_neighbors": [1]}, n_iter=0)
