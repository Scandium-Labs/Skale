"""Unit tests for evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.evaluation import (
    accuracy_score,
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score,
    calinski_harabasz_score,
    classification_report,
    cohen_kappa,
    confusion_matrix,
    davies_bouldin_score,
    expected_calibration_error,
    explained_variance_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    normalized_mutual_info_score,
    precision_score,
    r2_score,
    recall_score,
    reliability_curve,
    residual_summary,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
    specificity_score,
)


def test_confusion_matrix_and_binary_metrics():
    y_true = [0, 0, 1, 1, 1, 0]
    y_pred = [0, 1, 1, 1, 0, 0]
    matrix = confusion_matrix(y_true, y_pred)
    assert matrix.tolist() == [[2, 1], [1, 2]]
    assert accuracy_score(y_true, y_pred) == pytest.approx(4 / 6)
    assert precision_score(y_true, y_pred) == pytest.approx(2 / 3)
    assert recall_score(y_true, y_pred) == pytest.approx(2 / 3)
    assert f1_score(y_true, y_pred) == pytest.approx(2 / 3)
    assert specificity_score(y_true, y_pred) == pytest.approx(2 / 3)
    assert balanced_accuracy_score(y_true, y_pred) == pytest.approx(2 / 3)
    assert matthews_corrcoef(y_true, y_pred) == pytest.approx(1 / 3)
    assert -1.0 <= cohen_kappa(y_true, y_pred) <= 1.0


def test_multiclass_averages():
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 2, 2, 0, 0, 1]
    assert 0.0 <= f1_score(y_true, y_pred, average="macro") <= 1.0
    assert 0.0 <= f1_score(y_true, y_pred, average="weighted") <= 1.0
    assert "precision" in classification_report(y_true, y_pred)


def test_roc_auc_and_average_precision():
    y_true = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    assert roc_auc_score(y_true, scores) == pytest.approx(1.0)
    assert average_precision_score(y_true, scores) == pytest.approx(1.0)
    reversed_scores = [0.9, 0.8, 0.2, 0.1]
    assert roc_auc_score(y_true, reversed_scores) == pytest.approx(0.0)


def test_log_loss_and_calibration():
    y_true = [0, 1]
    probabilities = [0.9, 0.9]
    expected = -0.5 * (np.log(0.1) + np.log(0.9))
    assert log_loss(y_true, probabilities) == pytest.approx(expected)
    curve = reliability_curve(y_true, probabilities, n_bins=2)
    assert curve.counts.size >= 1
    assert expected_calibration_error(y_true, probabilities, n_bins=2) > 0
    assert brier_score(y_true, probabilities) == pytest.approx(0.41)


def test_regression_metrics():
    y_true = [3.0, -0.5, 2.0, 7.0]
    y_pred = [2.5, 0.0, 2.0, 8.0]
    assert mean_absolute_error(y_true, y_pred) == pytest.approx(0.5)
    assert mean_squared_error(y_true, y_pred) == pytest.approx(0.375)
    assert root_mean_squared_error(y_true, y_pred) == pytest.approx(np.sqrt(0.375))
    assert median_absolute_error(y_true, y_pred) == pytest.approx(0.5)
    assert r2_score([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert explained_variance_score([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    residual = residual_summary(y_true, y_pred)
    assert residual["mae"] == pytest.approx(0.5)
    assert 0.0 <= residual["fraction_zero_targets"] <= 1.0


def test_mape_handles_zero_targets():
    value = mean_absolute_percentage_error([0.0, 2.0], [0.0, 2.0])
    assert value == pytest.approx(0.0)


def test_clustering_metrics():
    X = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 0.0], [10.1, 0.0]])
    labels = np.array([0, 0, 1, 1])
    assert silhouette_score(X, labels) > 0.9
    assert adjusted_rand_score(labels, labels) == pytest.approx(1.0)
    assert normalized_mutual_info_score(labels, labels) == pytest.approx(1.0)
    assert davies_bouldin_score(X, labels) < 1.0
    assert calinski_harabasz_score(X, labels) > 10


def test_metric_shape_validation():
    with pytest.raises(ValueError):
        accuracy_score([1, 2], [1])
    with pytest.raises(ValueError):
        silhouette_score(np.zeros((3, 2)), np.array([0, 1, 2]))
