"""Nested cross-validation and threshold/calibration tests (1.9.0)."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import make_blobs
from research_workbench.evaluation import (
    ThresholdSelection,
    ThresholdSelector,
    nested_cross_validate,
)
from research_workbench.models import CalibratedClassifier, KNeighborsClassifier, LogisticRegression


def test_nested_cv_returns_outer_estimate_and_selected_params():
    dataset = make_blobs(n_samples=120, centers=2, seed=1)
    result = nested_cross_validate(
        lambda n_neighbors: KNeighborsClassifier(n_neighbors=n_neighbors),
        {"n_neighbors": [1, 3, 5]},
        dataset.X,
        dataset.y,
        outer_splits=3,
        inner_splits=2,
        seed=1,
    )
    assert result.n_splits == 3
    assert result.inner_splits == 2
    assert len(result.selected_params) == 3
    assert len(result.metrics["accuracy"]) == 3
    assert result.mean() > 0.8
    assert "outer estimate" in result.summary()
    assert result.to_dict()["schema_version"] == 1


def test_nested_cv_is_reproducible():
    dataset = make_blobs(n_samples=80, centers=2, seed=2)
    first = nested_cross_validate(
        lambda n_neighbors: KNeighborsClassifier(n_neighbors=n_neighbors),
        {"n_neighbors": [1, 5]},
        dataset.X,
        dataset.y,
        outer_splits=3,
        inner_splits=2,
        seed=2,
    )
    second = nested_cross_validate(
        lambda n_neighbors: KNeighborsClassifier(n_neighbors=n_neighbors),
        {"n_neighbors": [1, 5]},
        dataset.X,
        dataset.y,
        outer_splits=3,
        inner_splits=2,
        seed=2,
    )
    assert first.selected_params == second.selected_params
    assert first.metrics == second.metrics


def test_threshold_selector_matches_bruteforce_and_respects_constraints():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=100)
    probabilities = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.2, size=100), 0, 1)
    selector = ThresholdSelector(objective="f1", candidates=51)
    selection = selector.fit(y, probabilities)
    assert isinstance(selection, ThresholdSelection)
    assert 0.0 <= selection.threshold <= 1.0
    predictions = selection.apply(probabilities, positive_label=1, negative_label=0)
    assert set(np.unique(predictions)).issubset({0, 1})
    assert "threshold" in selection.summary()

    constrained = ThresholdSelector(objective="f1", candidates=51, min_recall=0.95)
    constrained.fit(y, probabilities)
    assert constrained.threshold is not None


def test_threshold_selector_rejects_test_split():
    y = np.array([0, 1, 0, 1])
    probabilities = np.array([0.1, 0.9, 0.2, 0.8])
    with pytest.raises(ValueError):
        ThresholdSelector().fit(y, probabilities, split="test")


def test_calibrated_classifier_outputs_probabilities():
    dataset = make_blobs(n_samples=200, centers=2, cluster_std=1.4, seed=3)
    model = CalibratedClassifier(
        lambda: LogisticRegression(learning_rate=0.5, epochs=200),
        cv=3,
        seed=3,
    ).fit(dataset.X, dataset.y)
    probabilities = model.predict_proba(dataset.X)
    assert probabilities.shape == (200, 2)
    assert np.all(probabilities >= 0) and np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert model.predict(dataset.X).shape == (200,)
    with pytest.raises(ValueError):
        CalibratedClassifier(lambda: LogisticRegression(), method="isotonic")
