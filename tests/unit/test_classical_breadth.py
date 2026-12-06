"""Tests for the new classical estimators."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import make_blobs, make_moons, make_regression, make_xor
from research_workbench.evaluation import accuracy_score
from research_workbench.exceptions import DataError
from research_workbench.models import (
    DecisionTreeClassifier,
    GaussianNB,
    KNeighborsClassifier,
    KNeighborsRegressor,
    RandomForestClassifier,
)


def test_knn_classifier_and_score_contract():
    dataset = make_blobs(n_samples=200, centers=2, cluster_std=0.7, seed=1)
    model = KNeighborsClassifier(n_neighbors=5).fit(dataset.X, dataset.y)
    predictions = model.predict(dataset.X)
    assert accuracy_score(dataset.y, predictions) > 0.95
    probabilities = model.predict_proba(dataset.X)
    assert probabilities.shape == (200, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert model.n_parameters == 0
    assert model.score(dataset.X, dataset.y) > 0.95


def test_knn_regressor():
    dataset = make_regression(n_samples=150, noise=0.1, seed=1)
    model = KNeighborsRegressor(n_neighbors=5).fit(dataset.X, dataset.y)
    assert model.score(dataset.X, dataset.y) > 0.5
    assert model.predict(dataset.X).shape == (150,)


def test_knn_validates_neighbors():
    dataset = make_blobs(n_samples=10, centers=2, seed=1)
    with pytest.raises(DataError):
        KNeighborsClassifier(n_neighbors=20).fit(dataset.X, dataset.y)


def test_gaussian_naive_bayes():
    dataset = make_blobs(n_samples=300, centers=2, cluster_std=0.8, seed=2)
    model = GaussianNB().fit(dataset.X, dataset.y)
    assert accuracy_score(dataset.y, model.predict(dataset.X)) > 0.9
    probabilities = model.predict_proba(dataset.X)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert model.score(dataset.X, dataset.y) > 0.9


def test_decision_tree_learns_xor_and_reports_importance():
    dataset = make_xor(n_samples=300, noise=0.05, seed=3)
    model = DecisionTreeClassifier(max_depth=5, seed=3).fit(dataset.X, dataset.y)
    assert accuracy_score(dataset.y, model.predict(dataset.X)) > 0.9
    assert model.feature_importances_ is not None
    assert np.isclose(model.feature_importances_.sum(), 1.0)
    assert model.score(dataset.X, dataset.y) > 0.9


def test_decision_tree_depth_limit_changes_fit():
    dataset = make_moons(n_samples=300, noise=0.2, seed=4)
    shallow = DecisionTreeClassifier(max_depth=1, seed=4).fit(dataset.X, dataset.y)
    deep = DecisionTreeClassifier(max_depth=6, seed=4).fit(dataset.X, dataset.y)
    assert deep.score(dataset.X, dataset.y) > shallow.score(dataset.X, dataset.y)


def test_decision_tree_rejects_bad_parameters():
    with pytest.raises(ValueError):
        DecisionTreeClassifier(criterion="mse")
    with pytest.raises(ValueError):
        DecisionTreeClassifier(min_samples_split=1)


def test_random_forest_is_reproducible_and_accurate():
    dataset = make_moons(n_samples=400, noise=0.15, seed=5)
    first = RandomForestClassifier(n_estimators=25, max_depth=6, seed=5).fit(dataset.X, dataset.y)
    second = RandomForestClassifier(n_estimators=25, max_depth=6, seed=5).fit(dataset.X, dataset.y)
    assert np.array_equal(first.predict(dataset.X), second.predict(dataset.X))
    assert accuracy_score(dataset.y, first.predict(dataset.X)) > 0.9
    assert first.feature_importances_ is not None
    assert len(first.estimators_) == 25


def test_random_forest_probabilities_and_validation():
    dataset = make_blobs(n_samples=200, centers=2, seed=6)
    model = RandomForestClassifier(n_estimators=10, max_depth=4, seed=6).fit(dataset.X, dataset.y)
    probabilities = model.predict_proba(dataset.X)
    assert probabilities.shape == (200, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    with pytest.raises(ValueError):
        RandomForestClassifier(n_estimators=0)
