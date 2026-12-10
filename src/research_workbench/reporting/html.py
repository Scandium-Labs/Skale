"""Standalone HTML report rendering."""

from __future__ import annotations

import json
from html import escape

__all__ = ["render_experiment_html"]

_STYLE = """
body { font-family: system-ui, -apple-system, Segoe UI, sans-serif; max-width: 960px;
       margin: 40px auto; padding: 0 18px; color: #17202a; line-height: 1.55; }
h1 { font-size: 1.7rem; margin-bottom: 0.2rem; }
h2 { font-size: 1.25rem; margin-top: 2rem; border-bottom: 1px solid #e5e7eb; padding-bottom: 4px; }
h3 { font-size: 1.05rem; margin-top: 1.4rem; }
code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
pre { background: #f6f8fa; padding: 12px; border-radius: 8px; overflow-x: auto; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; }
th, td { border: 1px solid #d5d8dc; padding: 7px 10px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
thead th { background: #eef2f7; }
.meta { color: #4b5563; font-size: 0.92rem; }
.sev-critical { color: #b91c1c; font-weight: 600; }
.sev-high { color: #c2410c; font-weight: 600; }
.sev-medium { color: #a16207; font-weight: 600; }
.sev-low, .sev-info { color: #374151; font-weight: 600; }
.note { background: #fff8e6; border-left: 4px solid #d97706; padding: 10px 14px; }
"""


def render_experiment_html(report) -> str:
    experiment = report.experiment
    parts: list[str] = []
    parts.append(
        f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>SKALE experiment: {escape(experiment.name)}</title><style>{_STYLE}</style></head><body>"""
    )
    parts.append(f"<h1>{escape(experiment.name)}</h1>")
    parts.append(
        f"<p class='meta'>id <code>{escape(experiment.id)}</code> · {escape(experiment.created_at)} · "
        f"status {escape(experiment.status)} · seed {experiment.seed}</p>"
    )
    parts.append("<h2>Configuration</h2>")
    parts.append(
        f"<pre>{escape(json.dumps(experiment.config, indent=2, default=str, sort_keys=True))}</pre>"
    )

    parts.append("<h2>Metrics</h2>")
    if experiment.metrics:
        rows = "".join(
            f"<tr><td>{escape(name)}</td><td>{value:.6g}</td></tr>"
            for name, value in sorted(experiment.metrics.items())
        )
        parts.append(
            f"<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{rows}</tbody></table>"
        )
    else:
        parts.append("<p>No metrics recorded.</p>")

    if experiment.model_summary:
        parts.append("<h2>Model</h2>")
        parts.append(f"<pre>{escape(experiment.model_summary)}</pre>")

    if report.diagnostics is not None:
        analysis = report.diagnostics
        parts.append("<h2>Diagnostics</h2>")
        if not analysis.report.results:
            parts.append("<p>No diagnostic issues were detected in the supplied evidence.</p>")
        for result in analysis.report.results:
            severity_class = f"sev-{result.severity.value}"
            parts.append(
                f"<h3>{escape(result.issue)} <span class='{severity_class}'>"
                f"({escape(result.severity.value)}, confidence {result.confidence:.0%})</span></h3>"
            )
            if result.evidence:
                rows = "".join(
                    f"<tr><td><code>{escape(str(key))}</code></td><td>{escape(str(value))}</td></tr>"
                    for key, value in result.evidence.items()
                )
                parts.append(f"<table><tbody>{rows}</tbody></table>")
            if result.possible_causes:
                parts.append("<p><strong>Candidate causes</strong></p><ul>")
                parts.extend(f"<li>{escape(cause)}</li>" for cause in result.possible_causes)
                parts.append("</ul>")
            if result.suggested_experiments:
                parts.append("<p><strong>Suggested experiments</strong></p><ul>")
                parts.extend(f"<li>{escape(item)}</li>" for item in result.suggested_experiments)
                parts.append("</ul>")
        parts.append(
            "<p class='note'>Confidence describes the diagnostic evidence, not the model's prediction "
            "confidence. Only a controlled experiment can show that a fix works.</p>"
        )

    if report.benchmark is not None:
        parts.append("<h2>Benchmark</h2>")
        parts.append("<pre>" + escape(report.benchmark.compare()) + "</pre>")

    environment = experiment.environment
    parts.append("<h2>Reproducibility</h2><ul>")
    for key in ("python", "platform", "numpy", "scipy", "sklearn", "torch", "git_commit"):
        if environment.get(key):
            parts.append(f"<li>{escape(key)}: {escape(str(environment[key]))}</li>")
    parts.append("</ul>")
    parts.append(
        "<p class='note'>A fixed seed does not guarantee bitwise reproducibility across hardware "
        "or BLAS versions. Test data was not used for model selection.</p>"
    )
    parts.append("</body></html>")
    return "\n".join(parts)
