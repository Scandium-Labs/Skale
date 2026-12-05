"""Human-readable explanations of diagnostic findings.

These functions only restate what the deterministic engine measured.  They never
add causal claims that are not supported by the evidence package.
"""

from __future__ import annotations

__all__ = ["explain_diagnostic_report", "SAFETY_NOTE"]

SAFETY_NOTE = (
    "Confidence here describes the diagnostic evidence, not the model's prediction confidence. "
    "Findings are candidates for investigation; only a controlled experiment can show that a fix works."
)


def explain_diagnostic_report(report, recommendations=None) -> str:
    if not report.results:
        return f"No diagnostic issues were detected in the supplied evidence.\n\n{SAFETY_NOTE}"

    lines = ["Diagnostic interpretation", "=" * 46, ""]
    lines.append(
        f"{len(report.results)} finding(s) were detected. They are ordered by severity and evidence strength."
    )
    lines.append("")
    for index, result in enumerate(report.results, start=1):
        lines.append(
            f"{index}. {result.issue} — {result.severity.value}, confidence {result.confidence:.0%}"
        )
        if result.evidence:
            measured = ", ".join(f"{key}={value}" for key, value in result.evidence.items())
            lines.append(f"   measured: {measured}")
        if result.possible_causes:
            lines.append("   candidate causes: " + "; ".join(result.possible_causes))
        if result.suggested_experiments:
            lines.append("   next experiments:")
            lines.extend(f"     - {item}" for item in result.suggested_experiments)
        lines.append("")

    if recommendations:
        lines.append("Ranked experiments")
        lines.append("-" * 17)
        for index, recommendation in enumerate(recommendations[:5], start=1):
            lines.append(
                f"{index}. {recommendation.experiment}\n"
                f"   reason: {recommendation.reason}\n"
                f"   expected observation: {recommendation.expected_observation}"
            )
        lines.append("")

    lines.append(SAFETY_NOTE)
    return "\n".join(lines)
