"""Model cards generated from a recorded experiment manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["render_model_card", "save_model_card"]


def _format_metric(name: str, value: float) -> str:
    return f"| {name} | {value:.6g} |"


def render_model_card(
    experiment,
    evaluation=None,
    diagnostics=None,
    intended_use: str = "Research and educational experiments on declared datasets.",
    limitations: list[str] | None = None,
) -> str:
    """Render a Markdown model card from recorded evidence.

    ``evaluation`` may be an ``EvaluationResult`` or a list of them.  No metric is
    computed here; the card only formats recorded values.
    """

    metrics = dict(experiment.metrics)
    evaluations = []
    if evaluation is not None:
        evaluations = evaluation if isinstance(evaluation, list) else [evaluation]
        for result in evaluations:
            values = result.to_dict().get("values", {}) if hasattr(result, "to_dict") else {}
            for name, value in values.items():
                metrics[f"{result.split}_{name}"] = value

    findings: list[dict[str, Any]] = []
    analysis = experiment.diagnostics if diagnostics is None else diagnostics
    if isinstance(analysis, dict):
        findings = analysis.get("report", {}).get("results", []) or []
    elif hasattr(analysis, "report"):
        findings = [result.to_dict() for result in analysis.report.results]

    lines = [
        f"# SKALE model card: {experiment.name}",
        "",
        f"- **Experiment ID:** `{experiment.id}`",
        f"- **Status:** {experiment.status}",
        f"- **Created:** {experiment.created_at}",
        f"- **Package version:** {experiment.package_version}",
        f"- **Code version:** {experiment.code_version}",
        f"- **Seed:** {experiment.seed}",
        "",
        "## Intended use",
        "",
        intended_use,
        "",
        "## Data",
        "",
        f"- **Dataset:** {experiment.dataset_name}",
        f"- **Dataset hash:** `{experiment.dataset_hash}`",
        f"- **Split manifest:** `{bool(experiment.split_manifest)}` recorded",
        "",
        "## Model",
        "",
        "```",
        experiment.model_summary or "Model summary not recorded.",
        "```",
        "",
        "## Configuration",
        "",
        "```json",
        __import__("json").dumps(experiment.config, indent=2, default=str, sort_keys=True),
        "```",
        "",
        "## Recorded metrics",
        "",
    ]
    if metrics:
        lines += ["| Metric | Value |", "|---|---:|"]
        lines += [_format_metric(name, value) for name, value in sorted(metrics.items())]
    else:
        lines.append("No metrics recorded.")

    lines += ["", "## Diagnostics", ""]
    if findings:
        for finding in findings:
            lines.append(
                f"- **{finding.get('code') or finding.get('issue')}** "
                f"({finding.get('severity')}, confidence {finding.get('confidence', 0):.0%})"
            )
            for limitation in finding.get("limitations", []):
                lines.append(f"  - limitation: {limitation}")
    else:
        lines.append("No diagnostic findings recorded.")

    lines += ["", "## Limitations", ""]
    default_limitations = [
        "Metrics are specific to the recorded dataset and split.",
        "The experiment is not a production benchmark or a claim of generalisation.",
        "Diagnostic findings are evidence-backed heuristics, not proven causes.",
        "A seed does not guarantee bitwise reproducibility across hardware/BLAS.",
    ]
    for item in default_limitations + list(limitations or []) + list(experiment.notes):
        lines.append(f"- {item}")

    lines += ["", "## Artifacts", ""]
    if experiment.artifacts:
        for artifact in experiment.artifacts:
            lines.append(
                f"- `{artifact.get('path')}` "
                f"({artifact.get('artifact_type', 'artifact')}, "
                f"checksum `{artifact.get('checksum', 'missing')}`)"
            )
    else:
        lines.append("No artifacts recorded.")

    lines += [
        "",
        "## Reproducibility",
        "",
        "- Configuration, seed, dataset hash and environment are recorded in the experiment manifest.",
        "- Verify artifact checksums before reuse.",
        "- Test data was not used for model selection.",
        "",
    ]
    return "\n".join(lines)


def save_model_card(path: str | Path, *args, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_model_card(*args, **kwargs), encoding="utf-8")
    return path
