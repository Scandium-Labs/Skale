"""Optional reference comparisons for SVM and gradient boosting."""

from __future__ import annotations

import numpy as np
import pytest

sklearn_svm = pytest.importorskip("sklearn.svm")
sklearn_ensemble = pytest.importorskip("sklearn.ensemble")

from research_workbench.data import make_blobs
from research_workbench.evaluation import accuracy_score, root_mean_squared_error
from research_workbench.models import GradientBoostingRegressor, LinearSVC


def test_linear_svc_accuracy_is_comparable_to_sklearn():
    dataset = make_blobs(n_samples=400, centers=2, cluster_std=0.8, seed=4)
    ours = LinearSVC(C=1.0, learning_rate=0.1, epochs=1000, seed=4).fit(dataset.X, dataset.y)
    reference = sklearn_svm.LinearSVC(C=1.0, loss="hinge", dual="auto").fit(dataset.X, dataset.y)
    ours_accuracy = accuracy_score(dataset.y, ours.predict(dataset.X))
    reference_accuracy = accuracy_score(dataset.y, reference.predict(dataset.X))
    assert ours_accuracy > 0.95
    assert ours_accuracy >= reference_accuracy - 0.05


def test_gradient_boosting_is_comparable_to_sklearn_on_smooth_target():
    rng = np.random.default_rng(5)
    X = rng.uniform(-3, 3, size=(250, 2))
    y = np.sin(X[:, 0]) + 0.5 * np.cos(X[:, 1]) + rng.normal(0, 0.05, 250)
    ours = GradientBoostingRegressor(n_estimators=60, learning_rate=0.1, max_depth=3, seed=5).fit(
        X, y
    )
    reference = sklearn_ensemble.GradientBoostingRegressor(
        n_estimators=60, learning_rate=0.1, max_depth=3, random_state=5
    ).fit(X, y)
    ours_rmse = root_mean_squared_error(y, ours.predict(X))
    reference_rmse = root_mean_squared_error(y, reference.predict(X))
    assert ours_rmse < 0.2
    assert reference_rmse < 0.2
    # Implementations differ in split details; both should be in the same range.
    assert ours_rmse < reference_rmse * 2
