"""Read-only assistant context.

The context builder selects recorded evidence from an experiment and produces a
bounded, redacted, deterministic package.  It never includes raw datasets or model
weights, and it never mutates the experiment.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .._version import __version__

__all__ = [
    "ExperimentContext",
    "AssistantContextBuilder",
    "build_experiment_context",
    "DEFAULT_INCLUDE",
    "SUPPORTED_INCLUDE",
    "CONTEXT_SCHEMA_VERSION",
]

CONTEXT_SCHEMA_VERSION = 1
DEFAULT_INCLUDE = (
    "model_summary",
    "training_history",
    "evaluation",
    "diagnostics",
    "configuration",
)
SUPPORTED_INCLUDE = (
    "model_summary",
    "training_history",
    "evaluation",
    "diagnostics",
    "configuration",
    "environment",
    "artifacts",
    "notes",
    "split_manifest",
)
_DROP_ORDER = (
    "environment",
    "artifacts",
    "configuration",
    "training_history",
    "model_summary",
    "notes",
    "split_manifest",
    "evaluation",
    "diagnostics",
)
_SENSITIVE_PARTS = ("key", "token", "secret", "password", "credential", "authorization")


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            if any(part in str(key).lower() for part in _SENSITIVE_PARTS):
                redacted[str(key)] = "[redacted]"
            else:
                redacted[str(key)] = _redact(item)
        return redacted
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str) and len(value) > 4000:
        return value[:4000] + "…"
    return value


def _truncate_strings(value: Any, limit: int) -> Any:
    if isinstance(value, dict):
        return {key: _truncate_strings(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        return [_truncate_strings(item, limit) for item in value]
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + "…"
    return value


@dataclass(slots=True)
class ExperimentContext:
    experiment_id: str
    name: str
    status: str
    seed: int
    fields: dict[str, Any]
    evidence_refs: list[str] = field(default_factory=list)
    included_fields: list[str] = field(default_factory=list)
    omitted_fields: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False
    schema_version: int = CONTEXT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != CONTEXT_SCHEMA_VERSION:
            raise ValueError(f"unsupported context schema version: {self.schema_version}")

    def __getitem__(self, key: str) -> Any:
        return self.fields[key]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "name": self.name,
            "status": self.status,
            "seed": self.seed,
            "fields": self.fields,
            "evidence_refs": list(self.evidence_refs),
            "included_fields": list(self.included_fields),
            "omitted_fields": list(self.omitted_fields),
            "provenance": dict(self.provenance),
            "truncated": self.truncated,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str)

    @property
    def size_chars(self) -> int:
        return len(self.to_json())


def _payload_size(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, indent=2, sort_keys=True, default=str))


def build_experiment_context(
    experiment,
    include: Iterable[str] = DEFAULT_INCLUDE,
    max_chars: int = 100_000,
) -> ExperimentContext:
    """Build a bounded, read-only context from an experiment record."""

    requested = tuple(include)
    unknown = set(requested) - set(SUPPORTED_INCLUDE)
    if unknown:
        raise ValueError(f"unsupported context fields: {sorted(unknown)}")
    if max_chars < 1000:
        raise ValueError("max_chars must be at least 1000")

    fields: dict[str, Any] = {}
    refs = [f"experiment:{experiment.id}"]
    for field_name in requested:
        if field_name == "model_summary":
            fields[field_name] = experiment.model_summary
            refs.append("model:summary")
        elif field_name == "training_history":
            fields[field_name] = _redact(experiment.history)
            refs.append("history")
        elif field_name == "evaluation":
            fields[field_name] = {
                "metrics": _redact(experiment.metrics),
                "results": _redact(experiment.evaluations),
            }
            refs.extend(f"metric:{name}" for name in experiment.metrics)
            for result in experiment.evaluations:
                split = result.get("split") if isinstance(result, dict) else None
                if split:
                    refs.append(f"evaluation:{split}")
        elif field_name == "diagnostics":
            fields[field_name] = _redact(experiment.diagnostics)
            findings = (
                experiment.diagnostics.get("report", {}).get("results", [])
                if isinstance(experiment.diagnostics, dict)
                else []
            )
            for finding in findings:
                code = finding.get("code") or finding.get("issue")
                if code:
                    refs.append(f"diagnostic:{code}")
        elif field_name == "configuration":
            fields[field_name] = _redact(experiment.config)
            refs.append("configuration")
        elif field_name == "environment":
            fields[field_name] = _redact(experiment.environment)
            refs.append("environment")
        elif field_name == "artifacts":
            fields[field_name] = _redact(experiment.artifacts)
            refs.extend(
                f"artifact:{artifact.get('path')}"
                for artifact in experiment.artifacts
                if isinstance(artifact, dict)
            )
        elif field_name == "notes":
            fields[field_name] = _redact(experiment.notes)
            refs.append("notes")
        elif field_name == "split_manifest":
            fields[field_name] = _redact(experiment.split_manifest)
            refs.append("split_manifest")

    payload = {
        "schema_version": CONTEXT_SCHEMA_VERSION,
        "experiment_id": experiment.id,
        "name": experiment.name,
        "status": experiment.status,
        "seed": experiment.seed,
        "fields": fields,
        "evidence_refs": refs,
        "included_fields": list(requested),
        "omitted_fields": [name for name in SUPPORTED_INCLUDE if name not in requested],
        "provenance": {
            "source": "experiment",
            "experiment_id": experiment.id,
            "package_version": __version__,
        },
        "truncated": False,
    }

    omitted = list(payload["omitted_fields"])
    truncated = False
    for field_name in _DROP_ORDER:
        if _payload_size(payload) <= max_chars:
            break
        if field_name in payload["fields"]:
            payload["fields"].pop(field_name)
            if field_name not in omitted:
                omitted.append(field_name)
            truncated = True
    if _payload_size(payload) > max_chars:
        payload["fields"] = _truncate_strings(payload["fields"], 2000)
        truncated = True
    if _payload_size(payload) > max_chars:
        payload["fields"] = _truncate_strings(payload["fields"], 500)
        truncated = True
    if _payload_size(payload) > max_chars:
        raise ValueError(
            "context exceeds max_chars even after dropping optional fields and "
            "truncating strings; increase max_chars or request fewer fields"
        )
    payload["omitted_fields"] = omitted
    payload["truncated"] = truncated
    return ExperimentContext(
        experiment_id=experiment.id,
        name=experiment.name,
        status=experiment.status,
        seed=experiment.seed,
        fields=payload["fields"],
        evidence_refs=refs,
        included_fields=list(requested),
        omitted_fields=omitted,
        provenance=payload["provenance"],
        truncated=truncated,
    )


class AssistantContextBuilder:
    """Resolve experiment IDs and build read-only context packages."""

    def __init__(self, registry=None) -> None:
        self.registry = registry

    def for_experiment(
        self,
        experiment,
        include: Iterable[str] = DEFAULT_INCLUDE,
        max_chars: int = 100_000,
    ) -> ExperimentContext:
        if isinstance(experiment, str):
            if self.registry is None:
                raise ValueError("a registry is required when passing an experiment id")
            experiment = self.registry.get(experiment)
        return build_experiment_context(experiment, include=include, max_chars=max_chars)
