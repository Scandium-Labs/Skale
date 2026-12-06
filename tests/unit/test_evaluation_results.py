"""Typed evaluation result and evaluator tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from research_workbench.evaluation import (
    ClassificationEvaluator,
    ClusteringEvaluator,
    EvaluationResult,
    MetricRecord,
    RegressionEvaluator,
)


def test_metric_record_validates_split_and_metadata():
    record = MetricRecord("accuracy", 0.9, "validation", "classification", True, 10)
    assert record.finite
    assert record.to_dict()["split"] == "validation"
    with pytest.raises(ValueError):
        MetricRecord("accuracy", 0.9, "tuning", "classification", True, 10)
    with pytest.raises(ValueError):
        MetricRecord("", 0.9, "test", "classification", True, 10)
    with pytest.raises(ValueError):
        MetricRecord("accuracy", 0.9, "test", "classification", True, -1)


def test_evaluation_result_rejects_mixed_splits():
    metrics = {
        "accuracy": MetricRecord("accuracy", 0.9, "test", "classification", True, 10),
        "loss": MetricRecord("loss", 0.1, "validation", "classification", False, 10),
    }
    with pytest.raises(ValueError, match="mixing splits"):
        EvaluationResult("classification", "test", metrics, 10)


def test_classification_evaluator_with_probabilities():
    truth = np.array([0, 0, 1, 1, 1, 0])
    scores = np.array([0.1, 0.4, 0.8, 0.7, 0.6, 0.2])
    result = ClassificationEvaluator().evaluate(truth, scores, split="validation")
    assert result.split == "validation"
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert "confusion_matrix" in result.details
    assert all(record.split == "validation" for record in result.metrics.values())
    assert "validation" in result.summary()
    assert "| Metric |" in result.markdown()


def test_classification_evaluator_without_scores_skips_ranking_metrics():
    result = ClassificationEvaluator().evaluate([0, 1, 0, 1], y_pred=[0, 1, 1, 1], split="train")
    assert "roc_auc" not in result.metrics
    assert result.warnings


def test_classification_single_class_is_explicitly_degenerate():
    result = ClassificationEvaluator().evaluate([1, 1, 1], [1, 1, 1], split="test")
    assert result["accuracy"] == 1.0
    assert "only one class" in result.warnings[0]


def test_multiclass_evaluator_with_probabilities():
    truth = np.array([0, 1, 2, 2])
    probabilities = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7], [0.2, 0.1, 0.7]])
    result = ClassificationEvaluator().evaluate(truth, probabilities)
    assert result["accuracy"] == pytest.approx(1.0)
    assert "log_loss" in result.metrics
    assert result.metadata["n_classes"] == 3


def test_regression_evaluator_and_zero_target_warning():
    result = RegressionEvaluator().evaluate([0.0, 2.0, 4.0], [0.0, 2.5, 3.5], split="test")
    assert result["mae"] == pytest.approx(1 / 3)
    assert result["r2"] > 0
    assert "residual_summary" in result.details
    assert any("near zero" in warning for warning in result.warnings)


def test_clustering_evaluator_internal_and_external_metrics():
    X = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 0.0], [10.1, 0.0]])
    labels = np.array([0, 0, 1, 1])
    internal = ClusteringEvaluator().evaluate(X, labels)
    assert internal["silhouette"] > 0.9
    assert "adjusted_rand_index" not in internal.metrics

    external = ClusteringEvaluator().evaluate(X, labels, true_labels=labels)
    assert external["adjusted_rand_index"] == pytest.approx(1.0)
    assert external["normalized_mutual_info"] == pytest.approx(1.0)


def test_evaluation_result_json_roundtrip():
    result = RegressionEvaluator().evaluate([1.0, 2.0, 3.0], [1.0, 2.2, 2.8])
    payload = json.loads(result.to_json())
    restored = EvaluationResult.from_dict(payload)
    assert restored.task == "regression"
    assert restored.split == "test"
    assert restored["mae"] == pytest.approx(result["mae"])
    assert restored.schema_version == 1


def test_evaluator_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        ClassificationEvaluator().evaluate([0, 1], [0.1, 0.9], split="tuning")
    with pytest.raises(ValueError):
        ClassificationEvaluator().evaluate([0, 1, 1], [0.1, 0.9])
    with pytest.raises(ValueError):
        RegressionEvaluator().evaluate([1, 2], [1])
    with pytest.raises(ValueError):
        ClusteringEvaluator().evaluate(np.zeros((3, 2)), np.array([0, 1]))


def test_metric_input_semantics_are_recorded():
    truth = np.array([0, 0, 1, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.7, 0.3])
    result = ClassificationEvaluator().evaluate(truth, scores, split="validation")
    assert result.metrics["accuracy"].input_kind == "label"
    assert result.metrics["f1"].averaging == "binary"
    assert result.metrics["f1"].threshold == 0.5
    assert result.metrics["roc_auc"].input_kind == "probability"
    assert result.metrics["log_loss"].input_kind == "probability"
    restored = EvaluationResult.from_dict(result.to_dict())
    assert restored.metrics["roc_auc"].input_kind == "probability"
    assert restored.metrics["f1"].averaging == "binary"

    regression = RegressionEvaluator().evaluate([1, 2], [1.1, 1.9])
    assert all(record.input_kind == "continuous" for record in regression.metrics.values())
