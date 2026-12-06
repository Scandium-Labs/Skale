"""Unit tests for classical models."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import make_blobs, make_regression
from research_workbench.evaluation.classification import accuracy_score
from research_workbench.evaluation.clustering import adjusted_rand_score
from research_workbench.evaluation.regression import r2_score
from research_workbench.exceptions import DataError
from research_workbench.models import PCA, KMeans, LinearRegression, LogisticRegression


def test_linear_regression_closed_form_recovers_parameters():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    weights = np.array([2.0, -1.0, 0.5])
    y = X @ weights + 0.3
    model = LinearRegression().fit(X, y)
    assert np.allclose(model.weights_, weights, atol=1e-10)
    assert model.bias_ == pytest.approx(0.3)
    assert r2_score(y, model.predict(X)) == pytest.approx(1.0)
    assert "ŷ" in model.equation(["a", "b", "c"])


def test_linear_regression_gradient_descent_improves():
    dataset = make_regression(n_samples=200, n_features=2, noise=0.5, seed=0)
    model = LinearRegression(method="gd", learning_rate=0.1, epochs=300).fit(dataset.X, dataset.y)
    assert model.history_ is not None
    assert model.history_.losses[-1] < model.history_.losses[0]
    assert r2_score(dataset.y, model.predict(dataset.X)) > 0.5


def test_ridge_shrinks_weights():
    from research_workbench.data import make_regression

    dataset = make_regression(n_samples=100, n_features=4, noise=0.1, seed=0)
    plain = LinearRegression().fit(dataset.X, dataset.y)
    ridge = LinearRegression(l2=100.0).fit(dataset.X, dataset.y)
    assert np.linalg.norm(ridge.weights_) < np.linalg.norm(plain.weights_)


def test_logistic_regression_separates_blobs():
    dataset = make_blobs(n_samples=300, centers=2, cluster_std=0.8, seed=2)
    model = LogisticRegression(learning_rate=0.5, epochs=400).fit(dataset.X, dataset.y)
    assert accuracy_score(dataset.y, model.predict(dataset.X)) > 0.95
    probabilities = model.predict_proba(dataset.X)
    assert probabilities.shape == (300, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert model.history_ is not None and model.history_.losses[-1] < model.history_.losses[0]
    assert "logit(p)" in model.equation(["a", "b"])


def test_logistic_regression_balanced_class_weight_boosts_minority_recall():
    from research_workbench.data import make_imbalanced
    from research_workbench.evaluation.classification import recall_score

    dataset = make_imbalanced(n_samples=600, minority_fraction=0.1, seed=4)
    plain = LogisticRegression(learning_rate=0.3, epochs=400).fit(dataset.X, dataset.y)
    balanced = LogisticRegression(learning_rate=0.3, epochs=400, class_weight="balanced").fit(
        dataset.X, dataset.y
    )
    plain_recall = recall_score(dataset.y, plain.predict(dataset.X), positive_label=1)
    balanced_recall = recall_score(dataset.y, balanced.predict(dataset.X), positive_label=1)
    assert balanced_recall >= plain_recall


def test_kmeans_recovers_blob_structure():
    dataset = make_blobs(n_samples=300, centers=3, cluster_std=0.5, seed=7)
    model = KMeans(n_clusters=3, seed=7, n_init=5).fit(dataset.X)
    assert adjusted_rand_score(dataset.y, model.labels_) > 0.9
    assert model.inertia_ < float("inf")
    assert model.history_ is not None
    assert model.history_.inertia[-1] <= model.history_.inertia[0] + 1e-6


def test_kmeans_rejects_too_many_clusters():
    dataset = make_blobs(n_samples=10, centers=2, seed=0)
    with pytest.raises(DataError):
        KMeans(n_clusters=20).fit(dataset.X)


def test_pca_reconstruction_and_variance():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5))
    model = PCA().fit(X)
    assert np.isclose(model.explained_variance_ratio_.sum(), 1.0)
    projected = model.transform(X)
    reconstructed = model.inverse_transform(projected)
    assert np.allclose(reconstructed, X, atol=1e-8)
    reduced = PCA(n_components=2).fit(X)
    assert reduced.transform(X).shape == (200, 2)
    assert reduced.cumulative_variance_ratio[-1] <= 1.0 + 1e-9


def test_kmeans_squared_distance_identity_matches_bruteforce():
    from research_workbench.models.clustering.kmeans import _squared_distances

    rng = np.random.default_rng(0)
    X = rng.normal(size=(37, 5))
    centers = rng.normal(size=(4, 5))
    fast = _squared_distances(X, centers)
    brute = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    assert np.allclose(fast, brute, atol=1e-10)
