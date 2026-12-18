"""Metric input validation, tie handling and memory bounds."""

from __future__ import annotations

import tracemalloc
import warnings

import numpy as np
import pytest

from skale.evaluation.calibration import brier_score, expected_calibration_error
from skale.evaluation.classification import (
    UndefinedMetricWarning,
    accuracy_score,
    average_precision_score,
    log_loss,
    precision_score,
    roc_auc_score,
)
from skale.evaluation.regression import mean_squared_error, r2_score


def test_average_precision_all_tied_returns_prevalence_and_ignores_order():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    scores = np.zeros(10)
    assert average_precision_score(y, scores) == pytest.approx(0.2)
    rng = np.random.default_rng(0)
    expected = average_precision_score(y, scores)
    for _ in range(20):
        order = rng.permutation(y.size)
        assert average_precision_score(y[order], scores[order]) == pytest.approx(expected)


def test_metrics_reject_nan_and_invalid_probabilities():
    with pytest.raises(ValueError, match="NaN|finite"):
        roc_auc_score([0, 1, 0, 1], [0.1, np.nan, 0.3, 0.9])
    with pytest.raises(ValueError, match="NaN|finite"):
        accuracy_score([0, 1, 1], [0, np.nan, 1])
    with pytest.raises(ValueError, match="probability"):
        log_loss([0, 1], [1.5, 0.2])
    with pytest.raises(ValueError, match="probability"):
        log_loss([0, 1], [0.5, -0.1])
    with pytest.raises(ValueError, match="NaN|finite"):
        brier_score([0, 1], [0.2, np.nan])
    with pytest.raises(ValueError, match="probability"):
        expected_calibration_error([0, 1], [0.2, 1.2])
    with pytest.raises(ValueError, match="NaN|finite"):
        mean_squared_error([1.0, 2.0], [1.0, np.nan])
    with pytest.raises(ValueError, match="NaN|finite"):
        r2_score([1.0, 2.0], [1.0, np.inf])


def test_zero_division_warns_and_is_configurable():
    y_true = [0, 1]
    y_pred = [0, 0]
    with pytest.warns(UndefinedMetricWarning, match="precision"):
        assert precision_score(y_true, y_pred) == 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert precision_score(y_true, y_pred, zero_division=1) == 1.0
        assert precision_score(y_true, y_pred, zero_division=0) == 0.0


def test_roc_auc_uses_bounded_memory_for_large_inputs():
    rng = np.random.default_rng(3)
    n = 20_000
    y = rng.integers(0, 2, size=n)
    scores = rng.random(n)
    tracemalloc.start()
    try:
        score = roc_auc_score(y, scores)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert 0.0 <= score <= 1.0
    assert peak < 50 * 1024 * 1024, f"peak {peak / 1024 / 1024:.1f} MB"
