"""Markdown report rendering."""

from __future__ import annotations

__all__ = ["render_experiment_markdown"]


def render_experiment_markdown(report) -> str:
    experiment = report.experiment
    lines = [
        f"# Experiment report: {experiment.name}",
        "",
        f"- **ID**: `{experiment.id}`",
        f"- **Created**: {experiment.created_at}",
        f"- **Status**: {experiment.status}",
        f"- **Seed**: {experiment.seed}",
        f"- **Dataset**: {experiment.dataset_name}",
        f"- **Dataset hash**: `{experiment.dataset_hash}`",
        f"- **Code version**: `{experiment.code_version}`",
        "",
        "## Configuration",
        "",
        "```json",
        __import__("json").dumps(experiment.config, indent=2, default=str, sort_keys=True),
        "```",
        "",
        "## Metrics",
        "",
    ]
    if experiment.metrics:
        lines += ["| Metric | Value |", "|---|---:|"]
        for name, value in sorted(experiment.metrics.items()):
            lines.append(f"| {name} | {value:.6g} |")
    else:
        lines.append("No metrics recorded.")

    if experiment.model_summary:
        lines += ["", "## Model", "", "```", experiment.model_summary, "```"]

    if report.diagnostics is not None:
        lines += ["", "## Diagnostics", ""]
        analysis = report.diagnostics
        if not analysis.report.results:
            lines.append("No diagnostic issues were detected in the supplied evidence.")
        for result in analysis.report.results:
            lines.append(
                f"### {result.issue} ({result.severity.value}, confidence {result.confidence:.0%})"
            )
            lines.append("")
            if result.evidence:
                lines.append("**Measured evidence**")
                lines.append("")
                for key, value in result.evidence.items():
                    lines.append(f"- `{key}`: {value}")
                lines.append("")
            if result.possible_causes:
                lines.append("**Candidate causes**")
                lines.append("")
                lines.extend(f"- {cause}" for cause in result.possible_causes)
                lines.append("")
            if result.suggested_experiments:
                lines.append("**Suggested experiments**")
                lines.append("")
                lines.extend(f"- {item}" for item in result.suggested_experiments)
                lines.append("")
        if analysis.recommendations:
            lines += ["### Ranked experiments", ""]
            for index, recommendation in enumerate(analysis.recommendations[:8], start=1):
                lines.append(
                    f"{index}. **{recommendation.experiment}** — {recommendation.reason} "
                    f"(expected: {recommendation.expected_observation})"
                )
            lines.append("")

    if report.benchmark is not None:
        from ..benchmarking.reports import render_markdown

        lines += ["", "## Benchmark", "", render_markdown(report.benchmark)]

    lines += ["", "## Reproducibility notes", ""]
    lines.append(f"- Environment: `{experiment.environment.get('platform')}`")
    for package in ("python", "numpy", "scipy", "matplotlib"):
        if experiment.environment.get(package):
            lines.append(f"- {package}: {experiment.environment[package]}")
    lines += [
        "- A fixed seed does not guarantee bitwise reproducibility across hardware or BLAS versions.",
        "- Test data was not used for model selection.",
        "",
    ]
    return "\n".join(lines)
