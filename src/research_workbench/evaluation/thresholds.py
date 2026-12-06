"""Validation-only decision-threshold selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .classification import f1_score, precision_score, recall_score

__all__ = ["ThresholdSelection", "ThresholdSelector"]


@dataclass(slots=True)
class ThresholdSelection:
    threshold: float
    objective: str
    score: float
    split: str
    n_samples: int
    candidates: list[float] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    schema_version: int = 1

    def summary(self) -> str:
        lines = [
            f"threshold={self.threshold:.4f} objective={self.objective} "
            f"score={self.score:.4f} split={self.split} n={self.n_samples}"
        ]
        for warning in self.warnings:
            lines.append(f"warning: {warning}")
        return "\n".join(lines)

    def apply(
        self, probabilities: np.ndarray, positive_label: Any = 1, negative_label: Any = 0
    ) -> np.ndarray:
        scores = np.asarray(probabilities, dtype=float).ravel()
        return np.where(scores >= self.threshold, positive_label, negative_label)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "threshold": self.threshold,
            "objective": self.objective,
            "score": self.score,
            "split": self.split,
            "n_samples": self.n_samples,
            "candidates": list(self.candidates),
            "warnings": list(self.warnings),
        }


class ThresholdSelector:
    """Select a binary decision threshold on validation data only."""

    def __init__(
        self,
        objective: str = "f1",
        candidates: int = 101,
        threshold: float | None = None,
        min_recall: float | None = None,
        min_precision: float | None = None,
    ) -> None:
        if objective not in {"f1", "precision", "recall"}:
            raise ValueError("objective must be 'f1', 'precision' or 'recall'")
        if candidates < 2:
            raise ValueError("candidates must be >= 2")
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        for name, value in (("min_recall", min_recall), ("min_precision", min_precision)):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        self.objective = objective
        self.candidates = int(candidates)
        self.threshold = threshold
        self.min_recall = min_recall
        self.min_precision = min_precision

    def fit(
        self,
        y_true: np.ndarray,
        probabilities: np.ndarray,
        split: str = "validation",
    ) -> ThresholdSelection:
        if split == "test":
            raise ValueError("threshold selection must not use the test split")
        truth = np.asarray(y_true).ravel()
        scores = np.asarray(probabilities, dtype=float).ravel()
        if truth.shape != scores.shape:
            raise ValueError("y_true and probabilities must have the same shape")
        if truth.size == 0:
            raise ValueError("empty validation set")
        if scores.min() < 0 or scores.max() > 1:
            raise ValueError("probabilities must be in [0, 1]")
        classes = np.unique(truth)
        if classes.size != 2:
            raise ValueError("threshold selection requires exactly two classes")
        warnings: list[str] = []
        if truth.size < 20:
            warnings.append("validation set is small; threshold is unstable")
        candidates = (
            [self.threshold]
            if self.threshold is not None
            else np.linspace(0.0, 1.0, self.candidates).tolist()
        )
        positive = classes[1]
        feasible: list[tuple[float, float]] = []
        for candidate in candidates:
            predictions = np.where(scores >= candidate, positive, classes[0])
            recall = recall_score(truth, predictions, positive_label=positive)
            precision = precision_score(truth, predictions, positive_label=positive)
            if self.min_recall is not None and recall < self.min_recall:
                continue
            if self.min_precision is not None and precision < self.min_precision:
                continue
            if self.objective == "precision":
                score = precision
            elif self.objective == "recall":
                score = recall
            else:
                score = f1_score(truth, predictions, positive_label=positive)
            feasible.append((float(candidate), float(score)))
        if not feasible:
            raise ValueError("no candidate threshold satisfies the requested constraints")
        threshold, score = max(feasible, key=lambda item: (item[1], -abs(item[0] - 0.5)))
        self.threshold = threshold
        return ThresholdSelection(
            threshold=threshold,
            objective=self.objective,
            score=score,
            split=split,
            n_samples=int(truth.size),
            candidates=[float(item[0]) for item in feasible],
            warnings=warnings,
        )

    def apply(
        self,
        probabilities: np.ndarray,
        threshold: float | None = None,
        positive_label: Any = 1,
        negative_label: Any = 0,
    ) -> np.ndarray:
        scores = np.asarray(probabilities, dtype=float).ravel()
        selected = self.threshold if threshold is None else threshold
        if selected is None:
            raise ValueError("fit the selector or pass a threshold")
        return np.where(scores >= selected, positive_label, negative_label)
