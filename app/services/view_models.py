"""Typed view models consumed by the dashboard.

These are display contracts.  They contain references to computed objects, not
recomputed metrics, and carry the identifiers needed to trace every number back
to an experiment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class MathView:
    function_name: str
    expression: str
    figure: Any
    derivative_value: float
    tangent_slope: float
    point: float


@dataclass(slots=True)
class OptimisationView:
    objective: str
    optimizer: str
    final_loss: float
    final_point: list[float]
    converged: bool
    iterations: int
    figure: Any
    table: list[dict[str, float]] = field(default_factory=list)


@dataclass(slots=True)
class TrainingRunView:
    run_id: str
    status: str
    config: dict[str, Any]
    metrics: dict[str, float]
    model_summary: str
    history: Any
    model: Any
    analysis: Any
    experiment: Any
    report_path: Path
    n_events: int
    snapshot_summary: dict[str, Any]
