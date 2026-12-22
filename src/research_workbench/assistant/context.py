"""Context builders: turn experiment artifacts into compact evidence packages.

Only measured values and recorded configuration are included.  Nothing is
inferred about data that was not observed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "model_evidence",
    "history_evidence",
    "experiment_evidence",
    "diagnostics_evidence",
    "format_evidence",
]


def model_evidence(model) -> dict[str, Any]:
    describe = getattr(model, "describe", None)
    payload: dict[str, Any] = {
        "type": type(model).__name__,
        "n_parameters": int(getattr(model, "n_parameters", 0)),
    }
    if callable(describe):
        payload.update(describe())
    summary = getattr(model, "summary", None)
    if callable(summary):
        try:
            payload["summary"] = summary()
        except Exception as exc:  # intentional: user-supplied model.summary() callback failure
            payload["summary_error"] = f"{type(exc).__name__}: {exc}"
    return payload


def _finite(values) -> list[float]:
    return [float(value) for value in values if np.isfinite(value)]


def history_evidence(history) -> dict[str, Any]:
    train = _finite(history.train_loss)
    val = _finite(history.val_loss)
    evidence: dict[str, Any] = {
        "n_epochs": len(train),
        "final_train_loss": train[-1] if train else None,
        "best_train_loss": min(train) if train else None,
    }
    if val:
        evidence.update(
            {
                "final_val_loss": val[-1],
                "best_val_loss": min(val),
                "best_val_epoch": int(np.argmin(val) + 1),
                "final_val_rank": int(np.argsort(np.argsort(val))[-1] + 1),
            }
        )
    if history.gradient_norm:
        norms = _finite(history.gradient_norm)
        if norms:
            evidence["median_gradient_norm"] = float(np.median(norms))
            evidence["max_gradient_norm"] = float(max(norms))
    if history.metrics:
        evidence["metrics"] = {
            name: float(values[-1]) for name, values in history.metrics.items() if values
        }
    evidence["warnings"] = list(history.warnings)
    return evidence


def experiment_evidence(experiment) -> dict[str, Any]:
    return {
        "id": experiment.id,
        "name": experiment.name,
        "status": experiment.status,
        "seed": experiment.seed,
        "dataset": experiment.dataset_name,
        "dataset_hash": experiment.dataset_hash,
        "metrics": dict(experiment.metrics),
        "config": dict(experiment.config),
        "environment": dict(experiment.environment),
        "code_version": experiment.code_version,
        "model_summary": experiment.model_summary,
    }


def diagnostics_evidence(analysis) -> dict[str, Any]:
    if hasattr(analysis, "report"):
        report = analysis.report
        recommendations = getattr(analysis, "recommendations", [])
    else:
        report = analysis
        recommendations = []
    return {
        "findings": [result.to_dict() for result in report.results],
        "recommendations": [item.to_dict() for item in recommendations],
        "notes": list(report.notes),
    }


def format_evidence(evidence: dict[str, Any]) -> str:
    """Render an evidence package as readable key/value lines."""

    lines: list[str] = []
    for key, value in evidence.items():
        if isinstance(value, dict):
            lines.append(f"{key}:")
            for nested_key, nested_value in value.items():
                lines.append(f"  {nested_key}: {nested_value}")
        elif isinstance(value, list):
            lines.append(f"{key}: {value}")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)
