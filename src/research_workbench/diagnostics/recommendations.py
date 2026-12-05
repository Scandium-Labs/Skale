"""Ranked, experiment-shaped recommendations.

A recommendation is never applied automatically.  It describes a change, the
evidence that motivates it, and the observation that would confirm or refute it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .base import DiagnosticResult, Severity

__all__ = ["Recommendation", "rank_recommendations", "EXPECTED_OBSERVATIONS"]


EXPECTED_OBSERVATIONS = {
    "possible_overfitting": "Validation loss stops diverging from training loss on the same split.",
    "possible_underfitting": "Training loss reaches a materially lower plateau.",
    "learning_rate_likely_too_high": "The loss decreases more smoothly with fewer upward spikes.",
    "learning_rate_likely_too_low": "The same loss level is reached in fewer epochs.",
    "possible_exploding_gradients": "Gradient norms stay within a stable range across epochs.",
    "possible_vanishing_gradients": "Earlier layers receive non-negligible gradients.",
    "possible_data_leakage": "Validation performance becomes consistent with a clean split.",
    "class_imbalance": "Minority-class recall improves without collapsing majority-class recall.",
    "noisy_training": "Loss variance falls while the downward trend is preserved.",
    "training_stalled": "The plateau either ends or is confirmed on validation data.",
    "best_checkpoint_not_used": "Reported metrics improve without additional training.",
    "dead_activations": "The fraction of exactly-zero activations falls.",
    "activation_saturation": "Pre-activation magnitudes move away from the saturating region.",
}


@dataclass(slots=True)
class Recommendation:
    experiment: str
    reason: str
    expected_observation: str
    issue: str
    severity: Severity
    confidence: float
    cost: int = 2

    @property
    def score(self) -> float:
        """Rank by evidence strength, relevance and implementation cost."""

        severity_weight = {"critical": 1.0, "high": 0.8, "medium": 0.55, "low": 0.35, "info": 0.2}[
            self.severity.value
        ]
        return float(severity_weight * self.confidence / max(self.cost, 1))

    def to_dict(self) -> dict:
        return {
            "experiment": self.experiment,
            "reason": self.reason,
            "expected_observation": self.expected_observation,
            "issue": self.issue,
            "severity": self.severity.value,
            "confidence": self.confidence,
            "cost": self.cost,
            "score": self.score,
        }


def _estimate_cost(experiment: str) -> int:
    text = experiment.lower()
    if any(
        word in text
        for word in ("more data", "augmentation", "cross-validation", "group-aware", "time-aware")
    ):
        return 3
    if any(word in text for word in ("sweep", "architecture", "residual", "capacity")):
        return 2
    return 1


def rank_recommendations(results: list[DiagnosticResult]) -> list[Recommendation]:
    """Flatten and rank every suggested experiment across findings."""

    recommendations: dict[str, Recommendation] = {}
    for result in results:
        expected = EXPECTED_OBSERVATIONS.get(
            result.issue, "The evidence for this issue changes measurably."
        )
        for experiment in result.suggested_experiments:
            candidate = Recommendation(
                experiment=experiment,
                reason=result.recommendation or result.issue,
                expected_observation=expected,
                issue=result.issue,
                severity=result.severity,
                confidence=result.confidence,
                cost=_estimate_cost(experiment),
            )
            existing = recommendations.get(experiment)
            if existing is None or candidate.score > existing.score:
                recommendations[experiment] = candidate
    return sorted(recommendations.values(), key=lambda item: item.score, reverse=True)
