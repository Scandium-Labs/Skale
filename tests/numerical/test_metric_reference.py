"""Metric definitions compared with scikit-learn references."""

from __future__ import annotations

import numpy as np
import pytest

from skale.data import make_blobs
from skale.evaluation import brier_score
from skale.evaluation.classification import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa,
    matthews_corrcoef,
    specificity_score,
)
from skale.evaluation.clustering import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from skale.evaluation.regression import (
    explained_variance_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

sklearn_metrics = pytest.importorskip("sklearn.metrics")


def test_classification_metrics_match_sklearn():
    y_true = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 0, 1, 0, 0, 1])
    scores = np.array([0.1, 0.6, 0.55, 0.9, 0.4, 0.2, 0.7, 0.3, 0.45, 0.8])

    assert balanced_accuracy_score(y_true, y_pred) == pytest.approx(
        sklearn_metrics.balanced_accuracy_score(y_true, y_pred)
    )
    assert matthews_corrcoef(y_true, y_pred) == pytest.approx(
        sklearn_metrics.matthews_corrcoef(y_true, y_pred)
    )
    assert cohen_kappa(y_true, y_pred) == pytest.approx(
        sklearn_metrics.cohen_kappa_score(y_true, y_pred)
    )
    assert specificity_score(y_true, y_pred) == pytest.approx(
        sklearn_metrics.recall_score(y_true, y_pred, pos_label=0)
    )
    assert average_precision_score(y_true, scores) == pytest.approx(
        sklearn_metrics.average_precision_score(y_true, scores)
    )
    assert brier_score(y_true, scores) == pytest.approx(
        sklearn_metrics.brier_score_loss(y_true, scores)
    )


def test_average_precision_ties_match_sklearn_and_ignore_row_order():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(100):
        n = int(rng.integers(8, 200))
        y = rng.integers(0, 2, n)
        if y.min() == y.max():
            continue
        scores = np.round(rng.random(n), 1)
        order = rng.permutation(n)
        expected = sklearn_metrics.average_precision_score(y, scores)
        assert average_precision_score(y, scores) == pytest.approx(expected, abs=1e-12)
        assert average_precision_score(y[order], scores[order]) == pytest.approx(
            expected, abs=1e-12
        )
        checked += 1
    assert checked > 50


def test_regression_metrics_match_sklearn():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.5, 2.5, 2.0, 5.0, 4.5])

    assert mean_absolute_error(y_true, y_pred) == pytest.approx(
        sklearn_metrics.mean_absolute_error(y_true, y_pred)
    )
    assert mean_squared_error(y_true, y_pred) == pytest.approx(
        sklearn_metrics.mean_squared_error(y_true, y_pred)
    )
    assert root_mean_squared_error(y_true, y_pred) == pytest.approx(
        np.sqrt(sklearn_metrics.mean_squared_error(y_true, y_pred))
    )
    assert r2_score(y_true, y_pred) == pytest.approx(sklearn_metrics.r2_score(y_true, y_pred))
    assert explained_variance_score(y_true, y_pred) == pytest.approx(
        sklearn_metrics.explained_variance_score(y_true, y_pred)
    )
    assert median_absolute_error(y_true, y_pred) == pytest.approx(
        sklearn_metrics.median_absolute_error(y_true, y_pred)
    )
    assert mean_absolute_percentage_error(y_true, y_pred) == pytest.approx(
        sklearn_metrics.mean_absolute_percentage_error(y_true, y_pred)
    )


def test_clustering_metrics_match_sklearn():
    dataset = make_blobs(n_samples=120, centers=3, cluster_std=0.5, seed=0)
    labels_pred = dataset.y.copy()
    labels_pred[labels_pred == 0] = 99

    assert silhouette_score(dataset.X, dataset.y) == pytest.approx(
        sklearn_metrics.silhouette_score(dataset.X, dataset.y)
    )
    assert davies_bouldin_score(dataset.X, dataset.y) == pytest.approx(
        sklearn_metrics.davies_bouldin_score(dataset.X, dataset.y)
    )
    assert calinski_harabasz_score(dataset.X, dataset.y) == pytest.approx(
        sklearn_metrics.calinski_harabasz_score(dataset.X, dataset.y)
    )
    assert adjusted_rand_score(dataset.y, labels_pred) == pytest.approx(
        sklearn_metrics.adjusted_rand_score(dataset.y, labels_pred)
    )
    assert normalized_mutual_info_score(dataset.y, labels_pred) == pytest.approx(
        sklearn_metrics.normalized_mutual_info_score(dataset.y, labels_pred)
    )


def test_calibration_metrics_reference_and_edge_cases():
    from skale.evaluation.calibration import (
        expected_calibration_error,
        maximum_calibration_error,
        reliability_curve,
    )

    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])

    curve = reliability_curve(y_true, y_prob, n_bins=2)
    assert len(curve.bin_centers) == 2
    ece = expected_calibration_error(y_true, y_prob, n_bins=2)
    mce = maximum_calibration_error(y_true, y_prob, n_bins=2)
    assert ece == pytest.approx(0.15, abs=1e-3)
    assert mce == pytest.approx(0.15, abs=1e-3)

    with pytest.raises(ValueError, match="empty arrays"):
        expected_calibration_error(np.array([]), np.array([]))

    with pytest.raises(ValueError, match="probability values must be within"):
        expected_calibration_error(y_true, np.array([-0.1, 0.2, 0.8, 1.5]))


def test_threshold_selector_reference_and_constraints():
    from skale.evaluation.thresholds import ThresholdSelector

    y_true = np.array([0] * 15 + [1] * 15)
    y_prob = np.linspace(0.01, 0.99, 30)

    selector = ThresholdSelector(objective="f1", candidates=51)
    selection = selector.fit(y_true, y_prob)
    assert 0.4 <= selection.threshold <= 0.6
    assert selection.score > 0.8

    preds = selection.apply(y_prob)
    assert len(preds) == 30

    with pytest.raises(ValueError, match="must not use the test split"):
        selector.fit(y_true, y_prob, split="test")

    with pytest.raises(ValueError, match="exactly two classes"):
        selector.fit(np.zeros(20), y_prob[:20])

