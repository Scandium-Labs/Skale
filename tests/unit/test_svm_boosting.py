"""Tests for the linear SVM and gradient-boosting regression (1.2.0)."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import make_blobs, make_regression
from research_workbench.evaluation import accuracy_score, root_mean_squared_error
from research_workbench.exceptions import DataError
from research_workbench.models import (
    DecisionTreeRegressor,
    GradientBoostingRegressor,
    LinearRegression,
    LinearSVC,
)


def test_linear_svc_classifies_blobs_and_exposes_scores():
    dataset = make_blobs(n_samples=300, centers=2, cluster_std=0.7, seed=1)
    model = LinearSVC(C=1.0, learning_rate=0.1, epochs=1000, seed=1).fit(dataset.X, dataset.y)
    assert accuracy_score(dataset.y, model.predict(dataset.X)) > 0.95
    assert model.score(dataset.X, dataset.y) > 0.95
    scores = model.decision_function(dataset.X[:5])
    assert scores.shape == (5,)
    assert model.loss_history_


def test_linear_svc_is_reproducible():
    dataset = make_blobs(n_samples=150, centers=2, seed=2)
    first = LinearSVC(seed=2).fit(dataset.X, dataset.y)
    second = LinearSVC(seed=2).fit(dataset.X, dataset.y)
    assert np.allclose(first.coef_, second.coef_)


def test_linear_svc_validation():
    with pytest.raises(ValueError):
        LinearSVC(C=0)
    with pytest.raises(ValueError):
        LinearSVC(learning_rate=0)
    with pytest.raises(ValueError):
        LinearSVC(epochs=0)
    dataset = make_blobs(n_samples=50, centers=3, seed=3)
    with pytest.raises(DataError):
        LinearSVC().fit(dataset.X, dataset.y)


def test_decision_tree_regressor_fits_nonlinear_function():
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, size=(300, 2))
    y = np.sin(X[:, 0]) + 0.5 * np.cos(X[:, 1])
    tree = DecisionTreeRegressor(max_depth=6, seed=0).fit(X, y)
    assert tree.score(X, y) > 0.9
    assert tree.feature_importances_ is not None
    assert np.isclose(tree.feature_importances_.sum(), 1.0)


def test_gradient_boosting_beats_linear_baseline():
    rng = np.random.default_rng(1)
    X = rng.uniform(-3, 3, size=(300, 2))
    y = np.sin(X[:, 0]) + 0.5 * np.cos(X[:, 1]) + rng.normal(0, 0.05, 300)
    boosting = GradientBoostingRegressor(
        n_estimators=60, learning_rate=0.1, max_depth=3, seed=1
    ).fit(X, y)
    linear = LinearRegression().fit(X, y)
    boosting_rmse = root_mean_squared_error(y, boosting.predict(X))
    linear_rmse = root_mean_squared_error(y, linear.predict(X))
    assert boosting_rmse < linear_rmse
    assert boosting_rmse < 0.2
    assert boosting.train_loss_[-1] < boosting.train_loss_[0]


def test_gradient_boosting_reproducible_and_staged():
    dataset = make_regression(n_samples=120, n_features=3, noise=0.2, seed=2)
    first = GradientBoostingRegressor(n_estimators=20, seed=2).fit(dataset.X, dataset.y)
    second = GradientBoostingRegressor(n_estimators=20, seed=2).fit(dataset.X, dataset.y)
    assert np.allclose(first.predict(dataset.X), second.predict(dataset.X))
    staged = list(first.staged_predict(dataset.X))
    assert len(staged) == 20
    assert np.allclose(staged[-1], first.predict(dataset.X))


def test_gradient_boosting_validation():
    with pytest.raises(ValueError):
        GradientBoostingRegressor(n_estimators=0)
    with pytest.raises(ValueError):
        GradientBoostingRegressor(learning_rate=0)
    with pytest.raises(ValueError):
        GradientBoostingRegressor(subsample=0)
    with pytest.raises(ValueError):
        GradientBoostingRegressor(subsample=1.5)


def test_gradient_boosting_subsample():
    dataset = make_regression(n_samples=100, noise=0.1, seed=3)
    model = GradientBoostingRegressor(n_estimators=20, subsample=0.7, seed=3).fit(
        dataset.X, dataset.y
    )
    assert model.predict(dataset.X).shape == (100,)
