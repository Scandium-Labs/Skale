"""Validated schemas for structured assistant output.

The provider may return JSON, but it never becomes authoritative by simply being
parsed.  Unknown keys, missing fields, wrong types and invalid proposals are
rejected with :class:`AssistantResponseError`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..exceptions import AssistantResponseError
from .proposals import ExperimentProposal

__all__ = [
    "AssistantObservation",
    "AssistantExplanation",
    "validate_explanation",
    "ASSISTANT_SCHEMA_VERSION",
]

ASSISTANT_SCHEMA_VERSION = 1

_ALLOWED_KEYS = {
    "schema_version",
    "summary",
    "observations",
    "interpretations",
    "limitations",
    "evidence_refs",
    "proposed_experiments",
}


@dataclass(frozen=True, slots=True)
class AssistantObservation:
    text: str
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise AssistantResponseError("observation text must be a non-empty string")
        if not all(isinstance(reference, str) for reference in self.evidence_refs):
            raise AssistantResponseError("observation evidence_refs must be strings")

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "evidence_refs": list(self.evidence_refs)}


def _string_list(payload: dict[str, Any], key: str) -> list[str]:
    value = payload.get(key, [])
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise AssistantResponseError(f"{key} must be a list of strings")
    return list(value)


@dataclass(slots=True)
class AssistantExplanation:
    summary: str
    observations: list[AssistantObservation] = field(default_factory=list)
    interpretations: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    proposed_experiments: list[ExperimentProposal] = field(default_factory=list)
    schema_version: int = ASSISTANT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ASSISTANT_SCHEMA_VERSION:
            raise AssistantResponseError(
                f"unsupported assistant schema version: {self.schema_version}"
            )
        if not isinstance(self.summary, str) or not self.summary.strip():
            raise AssistantResponseError("summary must be a non-empty string")
        if not all(isinstance(item, AssistantObservation) for item in self.observations):
            raise AssistantResponseError("observations must be AssistantObservation objects")
        for proposal in self.proposed_experiments:
            if not isinstance(proposal, ExperimentProposal):
                raise AssistantResponseError(
                    "proposed_experiments must be ExperimentProposal objects"
                )
            proposal.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "summary": self.summary,
            "observations": [observation.to_dict() for observation in self.observations],
            "interpretations": list(self.interpretations),
            "limitations": list(self.limitations),
            "evidence_refs": list(self.evidence_refs),
            "proposed_experiments": [proposal.to_dict() for proposal in self.proposed_experiments],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AssistantExplanation:
        if not isinstance(payload, dict):
            raise AssistantResponseError("assistant response must be a JSON object")
        unknown = set(payload) - _ALLOWED_KEYS
        if unknown:
            raise AssistantResponseError(f"unknown assistant response keys: {sorted(unknown)}")
        if "summary" not in payload:
            raise AssistantResponseError("assistant response is missing 'summary'")
        observations_payload = payload.get("observations", [])
        if not isinstance(observations_payload, list):
            raise AssistantResponseError("observations must be a list")
        observations = []
        for item in observations_payload:
            if isinstance(item, str):
                observations.append(AssistantObservation(item))
            elif isinstance(item, dict):
                if set(item) - {"text", "evidence_refs"}:
                    raise AssistantResponseError("observation contains unknown keys")
                observations.append(
                    AssistantObservation(
                        text=item.get("text", ""),
                        evidence_refs=tuple(item.get("evidence_refs", [])),
                    )
                )
            else:
                raise AssistantResponseError("each observation must be a string or object")
        proposals = []
        for item in payload.get("proposed_experiments", []):
            if not isinstance(item, dict):
                raise AssistantResponseError("proposed_experiments must be objects")
            try:
                proposals.append(ExperimentProposal.from_dict(item))
            except (TypeError, ValueError) as exc:
                raise AssistantResponseError(f"invalid proposed experiment: {exc}") from exc
        return cls(
            schema_version=int(payload.get("schema_version", ASSISTANT_SCHEMA_VERSION)),
            summary=payload["summary"],
            observations=observations,
            interpretations=_string_list(payload, "interpretations"),
            limitations=_string_list(payload, "limitations"),
            evidence_refs=_string_list(payload, "evidence_refs"),
            proposed_experiments=proposals,
        )


def validate_explanation(payload: dict[str, Any]) -> AssistantExplanation:
    return AssistantExplanation.from_dict(payload)
