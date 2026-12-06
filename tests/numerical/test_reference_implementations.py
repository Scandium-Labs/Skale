"""Reference comparisons against scikit-learn.

These tests are skipped when the optional ``reference`` extra is not installed.
They compare definitions under matching reduction/label conventions, not optimiser
implementations.
"""

from __future__ import annotations

import numpy as np
import pytest

sklearn_metrics = pytest.importorskip("sklearn.metrics")
sklearn_linear = pytest.importorskip("sklearn.linear_model")

from research_workbench.data import make_blobs
from research_workbench.evaluation.classification import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from research_workbench.models import LinearRegression, LogisticRegression
from research_workbench.neural_networks import BCEWithLogitsLoss, Tensor
from research_workbench.math_engine import stable_sigmoid


def test_classification_metrics_match_sklearn():
    y_true = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0, 1, 0])
    assert accuracy_score(y_true, y_pred) == pytest.approx(
        sklearn_metrics.accuracy_score(y_true, y_pred)
    )
    assert precision_score(y_true, y_pred) == pytest.approx(
        sklearn_metrics.precision_score(y_true, y_pred, zero_division=0)
    )
    assert recall_score(y_true, y_pred) == pytest.approx(
        sklearn_metrics.recall_score(y_true, y_pred, zero_division=0)
    )
    assert f1_score(y_true, y_pred) == pytest.approx(
        sklearn_metrics.f1_score(y_true, y_pred, zero_division=0)
    )
    assert f1_score(y_true, y_pred, average="macro") == pytest.approx(
        sklearn_metrics.f1_score(y_true, y_pred, average="macro", zero_division=0)
    )
    assert f1_score(y_true, y_pred, average="weighted") == pytest.approx(
        sklearn_metrics.f1_score(y_true, y_pred, average="weighted", zero_division=0)
    )


def test_roc_auc_matches_sklearn_with_ties():
    y_true = np.array([0, 0, 1, 1, 1, 0])
    scores = np.array([0.1, 0.4, 0.35, 0.8, 0.4, 0.2])
    assert roc_auc_score(y_true, scores) == pytest.approx(
        sklearn_metrics.roc_auc_score(y_true, scores)
    )


def test_log_loss_matches_sklearn():
    y_true = np.array([0, 1, 1, 0])
    probabilities = np.array([0.2, 0.7, 0.8, 0.3])
    assert log_loss(y_true, probabilities) == pytest.approx(
        sklearn_metrics.log_loss(y_true, probabilities)
    )


def test_linear_regression_closed_form_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = X @ np.array([1.5, -2.0, 0.25]) + 0.75 + rng.normal(scale=0.01, size=100)

    ours = LinearRegression().fit(X, y)
    reference = sklearn_linear.LinearRegression().fit(X, y)
    assert np.allclose(ours.weights_, reference.coef_, atol=1e-9)
    assert ours.bias_ == pytest.approx(reference.intercept_, abs=1e-9)


def test_logistic_regression_reaches_comparable_accuracy():
    dataset = make_blobs(n_samples=400, centers=2, cluster_std=0.8, seed=2)
    ours = LogisticRegression(learning_rate=0.5, epochs=600).fit(dataset.X, dataset.y)
    reference = sklearn_linear.LogisticRegression(max_iter=1000).fit(dataset.X, dataset.y)
    ours_accuracy = accuracy_score(dataset.y, ours.predict(dataset.X))
    reference_accuracy = accuracy_score(dataset.y, reference.predict(dataset.X))
    assert ours_accuracy > 0.95
    assert ours_accuracy >= reference_accuracy - 0.02


def test_bce_with_logits_matches_sklearn_log_loss():
    logits = np.array([[-2.0], [-0.5], [0.5], [2.0]])
    targets = np.array([[0.0], [1.0], [0.0], [1.0]])
    ours = float(BCEWithLogitsLoss()(Tensor(logits), Tensor(targets)).data)
    probabilities = stable_sigmoid(logits).ravel()
    reference = sklearn_metrics.log_loss(targets.ravel(), probabilities)
    assert ours == pytest.approx(reference, abs=1e-10)
