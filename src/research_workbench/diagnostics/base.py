"""Core diagnostic data structures and rule interface."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

__all__ = [
    "Severity",
    "DiagnosticResult",
    "DiagnosticContext",
    "DiagnosticsReport",
    "Rule",
    "DiagnosticThresholds",
]


class Severity(StrEnum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"

    @property
    def rank(self) -> int:
        return {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}[self.value]


@dataclass(slots=True)
class DiagnosticResult:
    """A single evidence-based finding.

    ``confidence`` describes confidence in the *diagnosis*, not in the model's
    predictions.  It is derived from the strength and consistency of the
    evidence, and is never presented as a probability without further testing.
    """

    issue: str
    severity: Severity
    confidence: float
    evidence: dict[str, Any]
    possible_causes: list[str] = field(default_factory=list)
    suggested_experiments: list[str] = field(default_factory=list)
    recommendation: str = ""
    rule: str = ""
    limitations: list[str] = field(default_factory=list)
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"unsupported diagnostic schema version: {self.schema_version}")
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))
        if isinstance(self.severity, str):
            self.severity = Severity(self.severity)

    @property
    def code(self) -> str:
        """Alias for the issue identifier used by persisted reports."""

        return self.issue

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "code": self.code,
            "issue": self.issue,
            "severity": self.severity.value,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "possible_causes": list(self.possible_causes),
            "suggested_experiments": list(self.suggested_experiments),
            "recommendation": self.recommendation,
            "rule": self.rule,
            "limitations": list(self.limitations),
        }

    def summary(self) -> str:
        evidence = ", ".join(f"{key}={_format(value)}" for key, value in self.evidence.items())
        return f"[{self.severity.value.upper()}] {self.issue} ({self.confidence:.0%})\n  evidence: {evidence}"


@dataclass(slots=True)
class DiagnosticThresholds:
    """Configurable thresholds.

    Defaults are heuristics, not universal truths.  Override them per task and
    dataset scale; the diagnostics engine never treats them as ground truth.
    """

    min_epochs: int = 5
    overfit_gap_ratio: float = 0.2
    overfit_val_rise: float = 0.05
    underfit_improvement_ratio: float = 0.1
    underfit_plateau_slope: float = 0.01
    lr_high_sign_flips: int = 2
    lr_low_improvement_ratio: float = 0.05
    exploding_multiplier: float = 10.0
    vanishing_norm: float = 1e-6
    leakage_gap_ratio: float = 0.1
    imbalance_minority_fraction: float = 0.15
    imbalance_recall: float = 0.5
    stalled_window: int = 10
    stalled_improvement_ratio: float = 0.01
    dead_activation_fraction: float = 0.5

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(slots=True)
class DiagnosticContext:
    """All evidence available to rules.

    Rules must tolerate missing fields.  Absence of evidence is recorded rather
    than guessed.
    """

    train_loss: list[float]
    val_loss: list[float] = field(default_factory=list)
    train_metrics: dict[str, list[float]] = field(default_factory=dict)
    val_metrics: dict[str, list[float]] = field(default_factory=dict)
    gradient_norm: list[float] = field(default_factory=list)
    parameter_norm: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)
    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    y_prob: np.ndarray | None = None
    train_X: np.ndarray | None = None
    test_X: np.ndarray | None = None
    activations: dict[str, dict[str, float]] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_history(cls, history, **kwargs) -> DiagnosticContext:
        return cls(
            train_loss=list(history.train_loss),
            val_loss=list(history.val_loss),
            train_metrics={
                k: list(v) for k, v in history.metrics.items() if k.startswith("train_")
            },
            val_metrics={k: list(v) for k, v in history.metrics.items() if k.startswith("val_")},
            gradient_norm=list(history.gradient_norm),
            parameter_norm=list(history.parameter_norm),
            learning_rate=list(history.learning_rate),
            **kwargs,
        )

    @property
    def n_epochs(self) -> int:
        return len(self.train_loss)

    def train_metric(self, name: str) -> list[float]:
        return self.train_metrics.get(name) or self.train_metrics.get(f"train_{name}", [])

    def val_metric(self, name: str) -> list[float]:
        return self.val_metrics.get(name) or self.val_metrics.get(f"val_{name}", [])


class Rule:
    """Base class for diagnostic rules."""

    name = "rule"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        raise NotImplementedError


@dataclass(slots=True)
class DiagnosticsReport:
    results: list[DiagnosticResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def sort(self) -> DiagnosticsReport:
        self.results.sort(key=lambda result: (result.severity.rank, -result.confidence))
        return self

    @property
    def critical(self) -> list[DiagnosticResult]:
        return [result for result in self.results if result.severity is Severity.CRITICAL]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "results": [result.to_dict() for result in self.results],
            "notes": list(self.notes),
            "summary": {
                severity.value: sum(1 for result in self.results if result.severity is severity)
                for severity in Severity
            },
        }

    def summary(self) -> str:
        if not self.results:
            return "No diagnostic issues found in the supplied evidence."
        lines = ["Diagnostics report", "=" * 60]
        for result in self.results:
            lines.append(result.summary())
            if result.possible_causes:
                lines.append("  possible causes: " + "; ".join(result.possible_causes))
            if result.suggested_experiments:
                lines.append("  suggested experiments:")
                lines.extend(f"    - {item}" for item in result.suggested_experiments)
            lines.append("")
        return "\n".join(lines).rstrip()


def _format(value: Any) -> str:
    if isinstance(value, float):
        if value != value:  # NaN
            return "nan"
        if abs(value) >= 1e4 or (value != 0 and abs(value) < 1e-4):
            return f"{value:.3e}"
        return f"{value:.4g}"
    return str(value)
