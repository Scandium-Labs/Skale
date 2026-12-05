"""Experiment proposals.

The assistant proposes configuration changes; it never applies them.  Each
proposal is a plain dictionary that a human can review, copy into a config, and
run deliberately.
"""

from __future__ import annotations

from typing import Any

__all__ = ["propose_experiments", "format_proposals"]


def propose_experiments(analysis, max_items: int = 5) -> list[dict[str, Any]]:
    if not hasattr(analysis, "recommendations"):
        return []
    proposals: list[dict[str, Any]] = []
    for recommendation in analysis.recommendations[:max_items]:
        proposals.append(
            {
                "issue": recommendation.issue,
                "experiment": recommendation.experiment,
                "reason": recommendation.reason,
                "expected_observation": recommendation.expected_observation,
                "approval_required": True,
                "status": "proposed",
            }
        )
    return proposals


def format_proposals(proposals: list[dict[str, Any]]) -> str:
    if not proposals:
        return "No experiment proposals: the assistant needs diagnostic evidence first."
    lines = ["Proposed experiments (approval required)", "=" * 40]
    for index, proposal in enumerate(proposals, start=1):
        lines.append(f"{index}. {proposal['experiment']}")
        lines.append(f"   issue: {proposal['issue']}")
        lines.append(f"   expected: {proposal['expected_observation']}")
    lines.append("")
    lines.append(
        "Nothing has been executed or applied. Approve a proposal explicitly before running it."
    )
    return "\n".join(lines)
