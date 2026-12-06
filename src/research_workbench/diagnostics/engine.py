"""Diagnostics engine that orchestrates rules and produces a ranked report."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import (
    DiagnosticContext,
    DiagnosticResult,
    DiagnosticsReport,
    DiagnosticThresholds,
    Rule,
)
from .recommendations import Recommendation, rank_recommendations
from .rules import DEFAULT_RULES

__all__ = ["ModelDiagnostics", "DiagnosticAnalysis", "diagnose"]

_LIMITATIONS = {
    "possible_overfitting": [
        "A single validation split can produce a gap by chance; confirm with cross-validation.",
        "Regularisation and evaluation timing can also change the train/validation gap.",
    ],
    "possible_underfitting": [
        "A slow optimiser can resemble insufficient capacity; inspect the loss slope first.",
    ],
    "learning_rate_likely_too_high": [
        "Batch noise can produce oscillation without an excessive global learning rate.",
    ],
    "learning_rate_likely_too_low": [
        "Small gradients can mimic a small learning rate; inspect gradient norms.",
    ],
    "possible_exploding_gradients": [
        "A single spike may be a transient batch effect; inspect per-layer norms.",
    ],
    "possible_vanishing_gradients": [
        "Small gradients are not automatically a failure; parameter scale and layer depth matter.",
    ],
    "possible_data_leakage": [
        "A validation-loss gap without row overlap is a signal, not proof of leakage.",
        "Heavy regularisation can also make validation loss lower than training loss.",
    ],
    "class_imbalance": [
        "Imbalance alone does not imply the model is wrong; error costs matter.",
    ],
    "noisy_training": [
        "Loss variance may reflect batch size or stochasticity, not instability.",
    ],
    "training_stalled": [
        "A plateau can be genuine convergence; inspect validation evidence before changing anything.",
    ],
    "best_checkpoint_not_used": [
        "The best validation epoch is not guaranteed to be the best test epoch.",
    ],
    "dead_activations": [
        "Some zero activations are normal for ReLU; inspect the pre-activation distribution.",
    ],
    "activation_saturation": [
        "Saturation thresholds depend on the activation function and input scale.",
    ],
}


@dataclass(slots=True)
class DiagnosticAnalysis:
    report: DiagnosticsReport
    recommendations: list[Recommendation] = field(default_factory=list)
    thresholds: DiagnosticThresholds = field(default_factory=DiagnosticThresholds)

    def show(self) -> str:
        text = self.report.summary()
        if self.recommendations:
            text += "\n\nRanked recommendations\n" + "=" * 60
            for index, recommendation in enumerate(self.recommendations[:8], start=1):
                text += (
                    f"\n{index}. {recommendation.experiment}"
                    f"\n   reason: {recommendation.reason}"
                    f"\n   expected: {recommendation.expected_observation}"
                )
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "report": self.report.to_dict(),
            "recommendations": [item.to_dict() for item in self.recommendations],
            "thresholds": self.thresholds.to_dict(),
        }


class ModelDiagnostics:
    """Run configurable rules over recorded training evidence.

    The engine is deterministic and offline.  It identifies *candidate* problems
    with explicit evidence; it does not claim causal proof.
    """

    def __init__(
        self,
        rules: list[Rule] | None = None,
        thresholds: DiagnosticThresholds | None = None,
    ) -> None:
        self.rules = list(rules) if rules is not None else list(DEFAULT_RULES)
        self.thresholds = thresholds or DiagnosticThresholds()

    def analyze(
        self,
        history=None,
        train_loss: list[float] | None = None,
        val_loss: list[float] | None = None,
        *,
        y_true=None,
        y_pred=None,
        y_prob=None,
        train_X=None,
        test_X=None,
        activations: dict[str, dict[str, float]] | None = None,
        config: dict[str, Any] | None = None,
    ) -> DiagnosticAnalysis:
        """Analyse a training history or raw loss arrays.

        Parameters are keyword-only after the two convenience loss arguments so
        that accidental positional misuse is caught early.
        """

        if history is not None and not hasattr(history, "train_loss"):
            if train_loss is not None:
                raise ValueError("provide either history or train_loss, not both")
            train_loss = [float(value) for value in history]
            history = None

        if history is not None:
            context = DiagnosticContext.from_history(
                history,
                y_true=None if y_true is None else np.asarray(y_true),
                y_pred=None if y_pred is None else np.asarray(y_pred),
                y_prob=None if y_prob is None else np.asarray(y_prob),
                train_X=None if train_X is None else np.asarray(train_X),
                test_X=None if test_X is None else np.asarray(test_X),
                activations=activations or {},
                config=config or {},
            )
        else:
            if train_loss is None:
                raise ValueError("provide either history or train_loss")
            context = DiagnosticContext(
                train_loss=[float(value) for value in train_loss],
                val_loss=[float(value) for value in (val_loss or [])],
                y_true=None if y_true is None else np.asarray(y_true),
                y_pred=None if y_pred is None else np.asarray(y_pred),
                y_prob=None if y_prob is None else np.asarray(y_prob),
                train_X=None if train_X is None else np.asarray(train_X),
                test_X=None if test_X is None else np.asarray(test_X),
                activations=activations or {},
                config=config or {},
            )

        results: list[DiagnosticResult] = []
        notes: list[str] = []
        for rule in self.rules:
            try:
                results.extend(rule.check(context, self.thresholds))
            except Exception as exc:  # a broken rule must not hide other evidence
                notes.append(f"rule {rule.name!r} failed: {exc}")
        report = DiagnosticsReport(results, notes).sort()
        for result in report.results:
            if not result.limitations:
                result.limitations.extend(
                    _LIMITATIONS.get(
                        result.issue,
                        ["Heuristic evidence; only a controlled experiment can confirm a cause."],
                    )
                )
        recommendations = rank_recommendations(report.results)
        return DiagnosticAnalysis(report, recommendations, self.thresholds)


def diagnose(train_loss, val_loss=None, **kwargs) -> DiagnosticAnalysis:
    """One-line convenience wrapper used in notebooks and the CLI."""

    return ModelDiagnostics().analyze(train_loss=train_loss, val_loss=val_loss, **kwargs)
