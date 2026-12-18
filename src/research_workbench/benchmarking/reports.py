"""Benchmark report rendering (Markdown and standalone HTML)."""

from __future__ import annotations

from html import escape

__all__ = ["render_markdown", "render_html"]


def render_markdown(results, statistical=None) -> str:
    aggregate = results.aggregate()
    models = sorted(aggregate)
    split_strategy = results.protocol.get("split_strategy", "fixed")
    split_text = {
        "fixed": "One split reused by every model and repetition (seed variance only)",
        "resample": "A new split for every repetition, shared by all models",
        "kfold": "Repeated k-fold splits, shared by all models",
    }.get(split_strategy, f"Split strategy: {split_strategy}")
    lines = [
        f"# Benchmark report: {results.dataset_name}",
        "",
        f"- Repetitions: {results.repetitions}",
        f"- Train samples: {results.protocol.get('n_train')}",
        f"- Test samples: {results.protocol.get('n_test')}",
        f"- {split_text}",
        "",
        "| Model | " + " | ".join(results.metric_names) + " |",
        "|---|" + "---|" * len(results.metric_names),
    ]
    for model in models:
        cells = []
        for name in results.metric_names:
            entry = aggregate[model].get(name, {})
            cells.append(f"{entry.get('mean', float('nan')):.4f} ± {entry.get('std', 0.0):.4f}")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Timing (mean)",
        "",
        "| Model | Train (ms) | Predict (ms) | Peak memory |",
        "|---|---:|---:|---:|",
    ]
    for model in models:
        rows = [run for run in results.runs if run.model == model]
        train = sum(run.train_seconds for run in rows) / len(rows) * 1000
        predict = sum(run.predict_seconds for run in rows) / len(rows) * 1000
        memories = [run.peak_memory_mb for run in rows if run.peak_memory_mb is not None]
        memory = f"{sum(memories) / len(memories):.1f} MB" if memories else "not measured"
        lines.append(f"| {model} | {train:.1f} | {predict:.2f} | {memory} |")
    if statistical:
        lines += [
            "",
            "## Statistical comparison",
            "",
            "| Metric | Baseline | Candidate | Δ | 95% CI | p | adjusted p | d_z | dropped | significant |",
            "|---|---|---|---:|---|---:|---:|---:|---:|:---:|",
        ]
        for metric, comparison in statistical.items():
            for row in comparison.comparisons:
                lines.append(
                    f"| {metric} | {row.baseline} | {row.candidate} | "
                    f"{row.mean_difference:+.4f} | "
                    f"[{row.ci_lower:+.4f}, {row.ci_upper:+.4f}] | "
                    f"{row.p_value:.4g} | {row.adjusted_p_value:.4g} | "
                    f"{row.effect_size:+.2f} | {row.n_dropped} | "
                    f"{'yes' if row.significant else 'no'} |"
                )
        family = next(iter(statistical.values())).family if statistical else "all"
        family_text = (
            "across all metrics and candidates" if family == "all" else "within each metric"
        )
        lines += [
            "",
            f"Paired by seed; Holm–Bonferroni correction applied {family_text}. "
            "Significance is not a claim of practical importance.",
        ]

    lines += [
        "",
        "## Protocol notes",
        "",
        "- Test data was never used for model selection.",
        "- Standard deviations describe run-to-run variation across seeds.",
        "- Timing excludes warm-up runs but remains sensitive to machine load.",
        "",
    ]
    return "\n".join(lines)


def render_html(results, statistical=None) -> str:
    aggregate = results.aggregate()
    models = sorted(aggregate)
    header = "".join(f"<th>{escape(name)}</th>" for name in results.metric_names)
    rows = []
    for model in models:
        cells = "".join(
            f"<td>{aggregate[model].get(name, {}).get('mean', float('nan')):.4f}"
            f" <span class='std'>± {aggregate[model].get(name, {}).get('std', 0.0):.4f}</span></td>"
            for name in results.metric_names
        )
        rows.append(f"<tr><th>{escape(model)}</th>{cells}</tr>")
    timing_rows = []
    for model in models:
        runs = [run for run in results.runs if run.model == model]
        train = sum(run.train_seconds for run in runs) / len(runs) * 1000
        predict = sum(run.predict_seconds for run in runs) / len(runs) * 1000
        timing_rows.append(
            f"<tr><th>{escape(model)}</th><td>{train:.1f}</td><td>{predict:.2f}</td></tr>"
        )
    statistical_html = ""
    if statistical:
        rows_html = []
        for metric, comparison in statistical.items():
            for row in comparison.comparisons:
                rows_html.append(
                    "<tr>"
                    f"<td>{escape(metric)}</td><td>{escape(row.baseline)}</td>"
                    f"<td>{escape(row.candidate)}</td>"
                    f"<td>{row.mean_difference:+.4f}</td>"
                    f"<td>[{row.ci_lower:+.4f}, {row.ci_upper:+.4f}]</td>"
                    f"<td>{row.p_value:.4g}</td><td>{row.adjusted_p_value:.4g}</td>"
                    f"<td>{row.effect_size:+.2f}</td><td>{row.n_dropped}</td>"
                    f"<td>{'yes' if row.significant else 'no'}</td>"
                    "</tr>"
                )
        statistical_html = (
            "<h2>Statistical comparison</h2>"
            "<table><thead><tr><th>Metric</th><th>Baseline</th><th>Candidate</th>"
            "<th>Δ</th><th>95% CI</th><th>p</th><th>adjusted p</th><th>d_z</th>"
            "<th>dropped</th><th>significant</th></tr></thead><tbody>"
            + "".join(rows_html)
            + "</tbody></table><p class='note'>Paired by seed; Holm–Bonferroni "
            "correction within each metric. Significance is not practical importance.</p>"
        )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Benchmark report</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 960px; margin: 40px auto; padding: 0 16px; color: #17202a; }}
h1 {{ font-size: 1.6rem; }}
table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
th, td {{ border: 1px solid #d5d8dc; padding: 8px 10px; text-align: right; }}
th:first-child {{ text-align: left; }}
thead th {{ background: #eef2f7; }}
.std {{ color: #6b7280; font-size: 0.85em; }}
.note {{ color: #4b5563; }}
</style></head><body>
<h1>Benchmark report: {escape(results.dataset_name)}</h1>
<p class="note">{results.repetitions} repetitions, {results.protocol.get("n_train")} train /
{results.protocol.get("n_test")} test rows, identical split for every model.</p>
<table><thead><tr><th>Model</th>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table>
{statistical_html}
<h2>Timing (mean)</h2>
<table><thead><tr><th>Model</th><th>Train (ms)</th><th>Predict (ms)</th></tr></thead>
<tbody>{"".join(timing_rows)}</tbody></table>
<p class="note">Test data was never used for model selection. Standard deviations
describe seed-to-seed variation. Timing excludes warm-up runs but remains
sensitive to machine load.</p>
</body></html>"""
