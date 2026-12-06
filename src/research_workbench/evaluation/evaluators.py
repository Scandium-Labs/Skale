"""Evaluator classes that return typed, split-labelled results."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from .calibration import brier_score, expected_calibration_error, reliability_curve
from .classification import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    specificity_score,
)
from .clustering import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from .regression import (
    explained_variance_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    residual_summary,
    root_mean_squared_error,
)
from .results import ALLOWED_SPLITS, EvaluationResult, MetricRecord

__all__ = [
    "ClassificationEvaluator",
    "RegressionEvaluator",
    "ClusteringEvaluator",
]

_DIRECTION = {
    "accuracy": True,
    "balanced_accuracy": True,
    "precision": True,
    "recall": True,
    "f1": True,
    "specificity": True,
    "matthews_corrcoef": True,
    "cohen_kappa": True,
    "roc_auc": True,
    "pr_auc": True,
    "log_loss": False,
    "brier_score": False,
    "ece": False,
    "mae": False,
    "mse": False,
    "rmse": False,
    "r2": True,
    "median_ae": False,
    "mape": False,
    "explained_variance": True,
    "silhouette": True,
    "davies_bouldin": False,
    "calinski_harabasz": True,
    "adjusted_rand_index": True,
    "normalized_mutual_info": True,
}


def _check_split(split: str) -> None:
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"split must be one of {ALLOWED_SPLITS}, got {split!r}")


def _metric(
    name: str,
    value: float,
    *,
    split: str,
    task: str,
    n_samples: int,
    notes: str = "",
) -> MetricRecord:
    return MetricRecord(
        name=name,
        value=float(value),
        split=split,
        task=task,
        higher_is_better=_DIRECTION.get(name, True),
        n_samples=n_samples,
        notes=notes,
    )


class ClassificationEvaluator:
    """Evaluate binary or multiclass predictions.

    Parameters
    ----------
    threshold:
        Probability threshold for binary predictions when scores are supplied.
    positive_label:
        Positive class for binary precision/recall/specificity.  Defaults to the
        second sorted class, matching the rest of the library.
    """

    def __init__(self, threshold: float = 0.5, positive_label: Any | None = None) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold = float(threshold)
        self.positive_label = positive_label

    def evaluate(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray | None = None,
        y_pred: np.ndarray | None = None,
        *,
        split: str = "test",
        metadata: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        _check_split(split)
        truth = np.asarray(y_true).ravel()
        if truth.size == 0:
            raise ValueError("y_true is empty")
        classes = np.unique(truth)
        if classes.size < 2:
            return EvaluationResult(
                task="classification",
                split=split,
                metrics={
                    "accuracy": _metric(
                        "accuracy", 1.0, split=split, task="classification", n_samples=truth.size
                    )
                },
                n_samples=int(truth.size),
                details={"classes": classes.tolist()},
                metadata={**(metadata or {}), "n_classes": int(classes.size)},
                warnings=["only one class is present; most classification metrics are undefined"],
            )

        probabilities: np.ndarray | None = None
        if y_score is not None:
            scores = np.asarray(y_score, dtype=float)
            if scores.shape[0] != truth.size:
                raise ValueError("y_score and y_true must have the same number of rows")
            if scores.ndim == 1:
                if scores.min() < 0.0 or scores.max() > 1.0:
                    raise ValueError("binary y_score must contain probabilities in [0, 1]")
                probabilities = scores
                predictions = (scores >= self.threshold).astype(int)
                if classes.size != 2:
                    raise ValueError("1-D probability scores require exactly two classes")
                predicted_labels = np.where(predictions == 1, classes[1], classes[0])
            elif scores.ndim == 2:
                if scores.shape[1] != classes.size:
                    raise ValueError(
                        f"y_score has {scores.shape[1]} columns but y_true has {classes.size} classes"
                    )
                if not np.allclose(scores.sum(axis=1), 1.0, atol=1e-5):
                    raise ValueError("multiclass y_score rows must sum to 1")
                probabilities = scores
                predicted_labels = classes[np.argmax(scores, axis=1)]
            else:
                raise ValueError("y_score must be 1-D or 2-D")
        elif y_pred is not None:
            predicted_labels = np.asarray(y_pred).ravel()
            if predicted_labels.shape[0] != truth.size:
                raise ValueError("y_pred and y_true must have the same number of rows")
        else:
            raise ValueError("provide y_score or y_pred")

        binary = classes.size == 2
        metrics: dict[str, MetricRecord] = {
            "accuracy": _metric(
                "accuracy",
                accuracy_score(truth, predicted_labels),
                split=split,
                task="classification",
                n_samples=truth.size,
            ),
            "balanced_accuracy": _metric(
                "balanced_accuracy",
                balanced_accuracy_score(truth, predicted_labels),
                split=split,
                task="classification",
                n_samples=truth.size,
            ),
            "cohen_kappa": _metric(
                "cohen_kappa",
                cohen_kappa(truth, predicted_labels),
                split=split,
                task="classification",
                n_samples=truth.size,
            ),
        }
        average = "binary" if binary else "macro"
        metrics["precision"] = _metric(
            "precision",
            precision_score(
                truth, predicted_labels, average=average, positive_label=self.positive_label
            ),
            split=split,
            task="classification",
            n_samples=truth.size,
            notes=average,
        )
        metrics["recall"] = _metric(
            "recall",
            recall_score(
                truth, predicted_labels, average=average, positive_label=self.positive_label
            ),
            split=split,
            task="classification",
            n_samples=truth.size,
            notes=average,
        )
        metrics["f1"] = _metric(
            "f1",
            f1_score(truth, predicted_labels, average=average, positive_label=self.positive_label),
            split=split,
            task="classification",
            n_samples=truth.size,
            notes=average,
        )
        if binary:
            metrics["specificity"] = _metric(
                "specificity",
                specificity_score(truth, predicted_labels, positive_label=self.positive_label),
                split=split,
                task="classification",
                n_samples=truth.size,
            )
            metrics["matthews_corrcoef"] = _metric(
                "matthews_corrcoef",
                matthews_corrcoef(truth, predicted_labels, positive_label=self.positive_label),
                split=split,
                task="classification",
                n_samples=truth.size,
            )

        details: dict[str, Any] = {
            "classes": classes.tolist(),
            "confusion_matrix": confusion_matrix(truth, predicted_labels, labels=classes).tolist(),
            "classification_report": classification_report(truth, predicted_labels),
        }
        warnings: list[str] = []
        if probabilities is not None:
            if binary:
                positive_scores = probabilities
                metrics["roc_auc"] = _metric(
                    "roc_auc",
                    roc_auc_score(truth, positive_scores, positive_label=self.positive_label),
                    split=split,
                    task="classification",
                    n_samples=truth.size,
                )
                metrics["log_loss"] = _metric(
                    "log_loss",
                    log_loss(truth, positive_scores),
                    split=split,
                    task="classification",
                    n_samples=truth.size,
                )
                metrics["brier_score"] = _metric(
                    "brier_score",
                    brier_score(
                        (
                            truth
                            == (
                                self.positive_label
                                if self.positive_label is not None
                                else classes[1]
                            )
                        ).astype(float),
                        positive_scores,
                    ),
                    split=split,
                    task="classification",
                    n_samples=truth.size,
                )
                metrics["ece"] = _metric(
                    "ece",
                    expected_calibration_error(
                        (
                            truth
                            == (
                                self.positive_label
                                if self.positive_label is not None
                                else classes[1]
                            )
                        ).astype(float),
                        positive_scores,
                    ),
                    split=split,
                    task="classification",
                    n_samples=truth.size,
                )
                details["calibration_curve"] = reliability_curve(
                    (
                        truth
                        == (self.positive_label if self.positive_label is not None else classes[1])
                    ).astype(float),
                    positive_scores,
                ).to_dict()
            else:
                metrics["log_loss"] = _metric(
                    "log_loss",
                    log_loss(truth, probabilities),
                    split=split,
                    task="classification",
                    n_samples=truth.size,
                )
        else:
            warnings.append(
                "no probability scores supplied; ranking and calibration metrics were skipped"
            )

        probability_metrics = {"roc_auc", "log_loss", "brier_score", "ece"}
        threshold_metrics = {
            "accuracy",
            "precision",
            "recall",
            "f1",
            "specificity",
            "matthews_corrcoef",
            "cohen_kappa",
        }
        for name, record in list(metrics.items()):
            metrics[name] = replace(
                record,
                input_kind="probability"
                if (probabilities is not None and name in probability_metrics)
                else "label",
                averaging=("binary" if binary else "macro")
                if name in {"precision", "recall", "f1"}
                else None,
                positive_label=self.positive_label if binary else None,
                threshold=self.threshold if name in threshold_metrics else None,
            )
        return EvaluationResult(
            task="classification",
            split=split,
            metrics=metrics,
            n_samples=int(truth.size),
            details=details,
            metadata={
                **(metadata or {}),
                "n_classes": int(classes.size),
                "threshold": self.threshold,
            },
            warnings=warnings,
        )


class RegressionEvaluator:
    """Evaluate continuous predictions."""

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        *,
        split: str = "test",
        metadata: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        _check_split(split)
        truth = np.asarray(y_true, dtype=float).ravel()
        prediction = np.asarray(y_pred, dtype=float).ravel()
        if truth.shape != prediction.shape:
            raise ValueError(f"shape mismatch: {truth.shape} vs {prediction.shape}")
        if truth.size == 0:
            raise ValueError("y_true is empty")
        metrics = {
            "mae": _metric(
                "mae",
                mean_absolute_error(truth, prediction),
                split=split,
                task="regression",
                n_samples=truth.size,
            ),
            "mse": _metric(
                "mse",
                mean_squared_error(truth, prediction),
                split=split,
                task="regression",
                n_samples=truth.size,
            ),
            "rmse": _metric(
                "rmse",
                root_mean_squared_error(truth, prediction),
                split=split,
                task="regression",
                n_samples=truth.size,
            ),
            "r2": _metric(
                "r2",
                r2_score(truth, prediction),
                split=split,
                task="regression",
                n_samples=truth.size,
            ),
            "median_ae": _metric(
                "median_ae",
                median_absolute_error(truth, prediction),
                split=split,
                task="regression",
                n_samples=truth.size,
            ),
            "mape": _metric(
                "mape",
                mean_absolute_percentage_error(truth, prediction),
                split=split,
                task="regression",
                n_samples=truth.size,
                notes="denominator floored at 1e-8",
            ),
            "explained_variance": _metric(
                "explained_variance",
                explained_variance_score(truth, prediction),
                split=split,
                task="regression",
                n_samples=truth.size,
            ),
        }
        warnings: list[str] = []
        zero_fraction = float(np.mean(np.abs(truth) < 1e-8))
        if zero_fraction:
            warnings.append(
                f"{zero_fraction:.1%} of targets are near zero; MAPE is unstable for those rows"
            )
        metrics = {
            name: replace(record, input_kind="continuous") for name, record in metrics.items()
        }
        return EvaluationResult(
            task="regression",
            split=split,
            metrics=metrics,
            n_samples=int(truth.size),
            details={"residual_summary": residual_summary(truth, prediction)},
            metadata=dict(metadata or {}),
            warnings=warnings,
        )


class ClusteringEvaluator:
    """Evaluate cluster assignments, with external metrics when truth is supplied."""

    def evaluate(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        true_labels: np.ndarray | None = None,
        *,
        split: str = "test",
        metadata: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        _check_split(split)
        features = np.asarray(X, dtype=float)
        assignments = np.asarray(labels).ravel()
        if features.ndim != 2:
            raise ValueError("X must be 2-D")
        if features.shape[0] != assignments.size:
            raise ValueError("X and labels have different numbers of rows")
        n_clusters = int(np.unique(assignments).size)
        metrics: dict[str, MetricRecord] = {}
        warnings: list[str] = []
        if n_clusters < 2:
            warnings.append("fewer than two clusters; internal clustering metrics are undefined")
        else:
            metrics["silhouette"] = _metric(
                "silhouette",
                silhouette_score(features, assignments),
                split=split,
                task="clustering",
                n_samples=assignments.size,
            )
            metrics["davies_bouldin"] = _metric(
                "davies_bouldin",
                davies_bouldin_score(features, assignments),
                split=split,
                task="clustering",
                n_samples=assignments.size,
            )
            metrics["calinski_harabasz"] = _metric(
                "calinski_harabasz",
                calinski_harabasz_score(features, assignments),
                split=split,
                task="clustering",
                n_samples=assignments.size,
            )

        details: dict[str, Any] = {
            "n_clusters": n_clusters,
            "cluster_sizes": {
                str(label): int(count)
                for label, count in zip(*np.unique(assignments, return_counts=True), strict=True)
            },
        }
        if true_labels is not None:
            truth = np.asarray(true_labels).ravel()
            if truth.shape[0] != assignments.size:
                raise ValueError("true_labels and labels have different lengths")
            metrics["adjusted_rand_index"] = _metric(
                "adjusted_rand_index",
                adjusted_rand_score(truth, assignments),
                split=split,
                task="clustering",
                n_samples=assignments.size,
            )
            metrics["normalized_mutual_info"] = _metric(
                "normalized_mutual_info",
                normalized_mutual_info_score(truth, assignments),
                split=split,
                task="clustering",
                n_samples=assignments.size,
            )
            details["n_true_classes"] = int(np.unique(truth).size)

        metrics = {name: replace(record, input_kind="labels") for name, record in metrics.items()}
        return EvaluationResult(
            task="clustering",
            split=split,
            metrics=metrics,
            n_samples=int(assignments.size),
            details=details,
            metadata=dict(metadata or {}),
            warnings=warnings,
        )
