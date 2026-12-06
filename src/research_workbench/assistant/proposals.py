"""Validated experiment proposals.

A proposal is a reviewable object, never an executed change.  The schema enforces
three rules:

1. every proposal requires explicit approval;
2. the status is one of a known set;
3. model-selection evaluations use validation data, never the test split.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ExperimentProposal",
    "proposal_from_recommendation",
    "proposals_from_experiment",
    "validate_proposal",
]

_ALLOWED_STATUS = {"proposed", "approved", "rejected", "completed"}
_ALLOWED_SPLITS = {"train", "validation"}


@dataclass(slots=True)
class ExperimentProposal:
    issue: str
    experiment: str
    reason: str
    expected_observation: str
    baseline_experiment_id: str | None = None
    config_change: dict[str, Any] = field(default_factory=dict)
    evaluation_metric: str | None = None
    evaluation_split: str = "validation"
    status: str = "proposed"
    approval_required: bool = True

    def validate(self) -> None:
        validate_proposal(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "issue": self.issue,
            "experiment": self.experiment,
            "reason": self.reason,
            "expected_observation": self.expected_observation,
            "baseline_experiment_id": self.baseline_experiment_id,
            "config_change": dict(self.config_change),
            "evaluation_metric": self.evaluation_metric,
            "evaluation_split": self.evaluation_split,
            "status": self.status,
            "approval_required": self.approval_required,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExperimentProposal:
        proposal = cls(**payload)
        proposal.validate()
        return proposal


def validate_proposal(proposal: ExperimentProposal) -> None:
    if not proposal.issue or not proposal.experiment:
        raise ValueError("a proposal needs an issue and an experiment description")
    if proposal.status not in _ALLOWED_STATUS:
        raise ValueError(f"status must be one of {sorted(_ALLOWED_STATUS)}")
    if not proposal.approval_required:
        raise ValueError("proposals must require explicit approval")
    if proposal.evaluation_split not in _ALLOWED_SPLITS:
        raise ValueError(
            "proposal evaluation split must be 'train' or 'validation'; "
            "the test split is never used for model selection"
        )
    if proposal.evaluation_metric is not None and not isinstance(proposal.evaluation_metric, str):
        raise TypeError("evaluation_metric must be a string or None")
    if not isinstance(proposal.config_change, dict):
        raise TypeError("config_change must be a dictionary")


def proposal_from_recommendation(
    recommendation: dict[str, Any],
    baseline_experiment_id: str | None = None,
    evaluation_metric: str | None = None,
) -> ExperimentProposal:
    proposal = ExperimentProposal(
        issue=str(recommendation.get("issue", "unspecified")),
        experiment=str(recommendation.get("experiment", "")),
        reason=str(recommendation.get("reason", "")),
        expected_observation=str(recommendation.get("expected_observation", "")),
        baseline_experiment_id=baseline_experiment_id,
        evaluation_metric=evaluation_metric,
    )
    proposal.validate()
    return proposal


def proposals_from_experiment(experiment) -> list[ExperimentProposal]:
    """Build proposals from a recorded experiment's diagnostics.

    Accepts an :class:`~research_workbench.experiments.Experiment` or its
    dictionary form.  Missing diagnostics produce an empty list rather than an
    invented recommendation.
    """

    diagnostics = (
        experiment.get("diagnostics", {})
        if isinstance(experiment, dict)
        else getattr(experiment, "diagnostics", {})
    ) or {}
    recommendations = (
        diagnostics.get("recommendations", []) if isinstance(diagnostics, dict) else []
    )
    experiment_id = (
        experiment.get("id") if isinstance(experiment, dict) else getattr(experiment, "id", None)
    )
    metrics = (
        experiment.get("metrics", {})
        if isinstance(experiment, dict)
        else getattr(experiment, "metrics", {})
    ) or {}
    evaluation_metric = (
        "val_loss"
        if "val_loss" in metrics
        else next((name for name in metrics if name != "test_accuracy"), None)
    )

    proposals: list[ExperimentProposal] = []
    seen: set[str] = set()
    for recommendation in recommendations:
        if not isinstance(recommendation, dict):
            continue
        text = str(recommendation.get("experiment", "")).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        proposals.append(
            proposal_from_recommendation(
                recommendation,
                baseline_experiment_id=experiment_id,
                evaluation_metric=evaluation_metric,
            )
        )
    return proposals
