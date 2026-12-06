"""Experiment record: the unit of reproducible research."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..config import environment_snapshot, set_seed

__all__ = ["Experiment", "new_experiment_id", "utc_now"]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_experiment_id() -> str:
    return f"exp_{uuid.uuid4().hex[:12]}"


@dataclass(slots=True)
class Experiment:
    name: str
    config: dict[str, Any] = field(default_factory=dict)
    seed: int = 42
    description: str = ""
    dataset_name: str = ""
    dataset_hash: str = ""
    model_summary: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    history: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    code_version: str | None = None
    status: str = "completed"
    notes: list[str] = field(default_factory=list)
    id: str = field(default_factory=new_experiment_id)
    created_at: str = field(default_factory=utc_now)
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"unsupported experiment schema version: {self.schema_version}")
        if not self.environment:
            self.environment = environment_snapshot()
        if self.code_version is None:
            self.code_version = self.environment.get("git_commit")
        if not 0 <= self.seed:
            raise ValueError("seed must be a non-negative integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Experiment:
        fields = {key: value for key, value in payload.items() if key in cls.__dataclass_fields__}
        return cls(**fields)

    def summary(self) -> str:
        metrics = ", ".join(f"{key}={value:.4g}" for key, value in sorted(self.metrics.items()))
        return (
            f"{self.id}  {self.name}  [{self.status}]\n"
            f"  created: {self.created_at}\n"
            f"  dataset: {self.dataset_name} ({self.dataset_hash[:12] if self.dataset_hash else 'no hash'})\n"
            f"  metrics: {metrics or 'none'}"
        )

    @classmethod
    def create(
        cls,
        name: str,
        config: dict[str, Any] | None = None,
        seed: int = 42,
        **kwargs,
    ) -> Experiment:
        set_seed(seed)
        return cls(name=name, config=dict(config or {}), seed=seed, **kwargs)
