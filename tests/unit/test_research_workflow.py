"""Cross-validation, interpretability and robustness tests (1.4.0)."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import StandardScaler, make_blobs
from research_workbench.evaluation import (
    accuracy_score,
    cross_validate,
    noise_robustness,
)
from research_workbench.interpretability import partial_dependence, permutation_importance
from research_workbench.models import LogisticRegression


def test_cross_validation_mean_and_std():
    dataset = make_blobs(n_samples=200, centers=2, cluster_std=0.8, seed=1)
    result = cross_validate(
        lambda: LogisticRegression(learning_rate=0.5, epochs=150),
        dataset.X,
        dataset.y,
        n_splits=4,
        seed=1,
    )
    assert result.n_splits == 4
    assert len(result.metrics["accuracy"]) == 4
    assert result.mean("accuracy") > 0.9
    assert result.std("accuracy") >= 0
    assert "accuracy" in result.summary()
    assert result.to_dict()["schema_version"] == 1
    with pytest.raises(ValueError):
        cross_validate(lambda: LogisticRegression(), dataset.X, dataset.y, n_splits=1)


def test_permutation_importance_identifies_signal_feature():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] > 0).astype(int)
    model = LogisticRegression(learning_rate=0.5, epochs=300).fit(X, y)
    importance = permutation_importance(
        model, X, y, accuracy_score, n_repeats=5, seed=0, feature_names=["signal", "noise"]
    )
    assert importance.means["signal"] > importance.means["noise"]
    assert importance.means["signal"] > 0
    assert "signal" in importance.summary()
    assert "features" in importance.to_dict()


def test_partial_dependence_shapes():
    dataset = make_blobs(n_samples=120, centers=2, seed=2)
    model = LogisticRegression(learning_rate=0.5, epochs=100).fit(dataset.X, dataset.y)
    dependence = partial_dependence(
        model, dataset.X, feature=0, n_points=7, response="predict_proba"
    )
    assert dependence.grid.shape == (7,)
    assert dependence.average.shape == (7,)
    assert np.all((dependence.average >= 0) & (dependence.average <= 1))
    with pytest.raises(ValueError):
        partial_dependence(model, dataset.X, feature=5)
    with pytest.raises(ValueError):
        partial_dependence(model, dataset.X, feature=0, response="logits")


def test_noise_robustness_reports_degradation():
    dataset = make_blobs(n_samples=200, centers=2, cluster_std=0.8, seed=3)
    scaler = StandardScaler().fit(dataset.X)
    X = scaler.transform(dataset.X)
    model = LogisticRegression(learning_rate=0.5, epochs=200).fit(X, dataset.y)
    result = noise_robustness(
        model, X, dataset.y, accuracy_score, noise_std=0.5, n_repeats=3, seed=3
    )
    assert result.clean > 0.9
    assert np.isfinite(result.perturbed_mean)
    assert result.n_repeats == 3
    assert "relative drop" in result.summary()
    assert result.to_dict()["schema_version"] == 1
    with pytest.raises(ValueError):
        noise_robustness(model, X, dataset.y, accuracy_score, noise_std=-1)


def test_missing_value_robustness_and_distribution_shift():
    from research_workbench.evaluation import (
        distribution_shift_evaluation,
        missing_value_robustness,
    )

    dataset = make_blobs(n_samples=200, centers=2, cluster_std=0.8, seed=4)
    scaler = StandardScaler().fit(dataset.X)
    X = scaler.transform(dataset.X)
    model = LogisticRegression(learning_rate=0.5, epochs=200).fit(X, dataset.y)
    missing = missing_value_robustness(
        model, X, dataset.y, accuracy_score, missing_fraction=0.2, n_repeats=3, seed=4
    )
    assert missing.perturbation == "missing_values"
    assert missing.clean > 0.9
    assert missing.to_dict()["details"]["missing_fraction"] == 0.2

    shifted_X = scaler.transform(dataset.X + 2.0)
    shift = distribution_shift_evaluation(model, X, dataset.y, shifted_X, dataset.y, accuracy_score)
    assert shift.delta < 0
    assert shift.degradation > 0
    assert "reference" in shift.summary()
    assert shift.to_dict()["schema_version"] == 1
