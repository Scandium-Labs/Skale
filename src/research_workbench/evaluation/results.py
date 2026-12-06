"""Typed evaluation results.

A bare ``{"accuracy": 0.91}`` cannot say which split produced the number or
whether higher is better.  ``EvaluationResult`` carries the split, task, sample
count, metric direction and schema version with every value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

__all__ = [
    "MetricRecord",
    "EvaluationResult",
    "ALLOWED_SPLITS",
    "EVALUATION_SCHEMA_VERSION",
]

ALLOWED_SPLITS = ("train", "validation", "test", "external")
EVALUATION_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class MetricRecord:
    name: str
    value: float
    split: str
    task: str
    higher_is_better: bool
    n_samples: int
    notes: str = ""
    input_kind: str = "unknown"
    averaging: str | None = None
    positive_label: Any = None
    threshold: float | None = None

    def __post_init__(self) -> None:
        if self.split not in ALLOWED_SPLITS:
            raise ValueError(f"split must be one of {ALLOWED_SPLITS}, got {self.split!r}")
        if self.n_samples < 0:
            raise ValueError("n_samples must be non-negative")
        if not self.name:
            raise ValueError("metric name must not be empty")

    @property
    def finite(self) -> bool:
        return bool(np.isfinite(self.value))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": float(self.value),
            "split": self.split,
            "task": self.task,
            "higher_is_better": self.higher_is_better,
            "n_samples": self.n_samples,
            "notes": self.notes,
            "input_kind": self.input_kind,
            "averaging": self.averaging,
            "positive_label": self.positive_label,
            "threshold": self.threshold,
            "finite": self.finite,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MetricRecord:
        return cls(
            name=payload["name"],
            value=float(payload["value"]),
            split=payload["split"],
            task=payload["task"],
            higher_is_better=bool(payload["higher_is_better"]),
            n_samples=int(payload["n_samples"]),
            notes=payload.get("notes", ""),
            input_kind=payload.get("input_kind", "unknown"),
            averaging=payload.get("averaging"),
            positive_label=payload.get("positive_label"),
            threshold=payload.get("threshold"),
        )


@dataclass(slots=True)
class EvaluationResult:
    task: str
    split: str
    metrics: dict[str, MetricRecord]
    n_samples: int
    details: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    schema_version: int = EVALUATION_SCHEMA_VERSION
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    def __post_init__(self) -> None:
        if self.schema_version != EVALUATION_SCHEMA_VERSION:
            raise ValueError(f"unsupported evaluation schema version: {self.schema_version}")
        if self.split not in ALLOWED_SPLITS:
            raise ValueError(f"split must be one of {ALLOWED_SPLITS}, got {self.split!r}")
        if self.n_samples < 0:
            raise ValueError("n_samples must be non-negative")
        for name, record in self.metrics.items():
            if record.split != self.split:
                raise ValueError(
                    f"metric {name!r} reports split {record.split!r} but the result "
                    f"split is {self.split!r}; mixing splits in one result is not allowed"
                )

    def __getitem__(self, name: str) -> float:
        return self.metrics[name].value

    def get(self, name: str, default: float | None = None) -> float | None:
        record = self.metrics.get(name)
        return record.value if record is not None else default

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task": self.task,
            "split": self.split,
            "n_samples": self.n_samples,
            "created_at": self.created_at,
            "metrics": {name: record.to_dict() for name, record in self.metrics.items()},
            "values": {name: record.value for name, record in self.metrics.items()},
            "details": self.details,
            "metadata": self.metadata,
            "warnings": list(self.warnings),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str, sort_keys=True)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvaluationResult:
        return cls(
            schema_version=int(payload.get("schema_version", 1)),
            task=payload["task"],
            split=payload["split"],
            n_samples=int(payload["n_samples"]),
            metrics={
                name: MetricRecord.from_dict(record)
                for name, record in payload.get("metrics", {}).items()
            },
            details=dict(payload.get("details", {})),
            metadata=dict(payload.get("metadata", {})),
            warnings=list(payload.get("warnings", [])),
            created_at=payload.get("created_at", datetime.now(UTC).isoformat(timespec="seconds")),
        )

    def summary(self) -> str:
        lines = [
            f"{self.task} evaluation — split={self.split}, n={self.n_samples}",
        ]
        for name in sorted(self.metrics):
            record = self.metrics[name]
            direction = "↑" if record.higher_is_better else "↓"
            value = f"{record.value:.4f}" if record.finite else "undefined"
            lines.append(f"  {name:<22} {value:>10} {direction}")
        for warning in self.warnings:
            lines.append(f"  warning: {warning}")
        return "\n".join(lines)

    def markdown(self) -> str:
        lines = [
            f"### {self.task} evaluation",
            "",
            f"- Split: **{self.split}**",
            f"- Samples: **{self.n_samples}**",
            f"- Schema: {self.schema_version}",
            "",
            "| Metric | Value | Direction |",
            "|---|---:|:---:|",
        ]
        for name in sorted(self.metrics):
            record = self.metrics[name]
            value = f"{record.value:.4f}" if record.finite else "undefined"
            direction = "higher" if record.higher_is_better else "lower"
            lines.append(f"| {name} | {value} | {direction} |")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover
        return f"EvaluationResult(task={self.task!r}, split={self.split!r}, metrics={len(self.metrics)})"
