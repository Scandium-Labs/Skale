"""Paired statistical comparisons for benchmark results.

The default comparison is a paired bootstrap confidence interval plus a paired
t-test and a paired effect size (Cohen's d_z).  Multiple model comparisons within
one metric are corrected with Holm–Bonferroni by default.

Assumptions and limits are explicit: samples must be paired by seed, the number
of pairs is usually small, and a significant difference is not automatically
practically important.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "ModelComparison",
    "StatisticalComparison",
    "paired_difference_statistics",
    "holm_bonferroni",
    "compare_models",
]


@dataclass(slots=True)
class ModelComparison:
    metric: str
    baseline: str
    candidate: str
    baseline_mean: float
    candidate_mean: float
    mean_difference: float
    ci_lower: float
    ci_upper: float
    p_value: float
    adjusted_p_value: float
    effect_size: float
    n_pairs: int
    alpha: float
    significant: bool
    method: str = "paired bootstrap CI + paired t-test"

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "baseline_mean": self.baseline_mean,
            "candidate_mean": self.candidate_mean,
            "mean_difference": self.mean_difference,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "p_value": self.p_value,
            "adjusted_p_value": self.adjusted_p_value,
            "effect_size": self.effect_size,
            "n_pairs": self.n_pairs,
            "alpha": self.alpha,
            "significant": self.significant,
            "method": self.method,
        }


@dataclass(slots=True)
class StatisticalComparison:
    metric: str
    baseline: str
    comparisons: list[ModelComparison]
    alpha: float = 0.05
    correction: str = "holm"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "baseline": self.baseline,
            "alpha": self.alpha,
            "correction": self.correction,
            "comparisons": [comparison.to_dict() for comparison in self.comparisons],
            "notes": list(self.notes),
        }

    def table(self) -> list[dict[str, Any]]:
        return [comparison.to_dict() for comparison in self.comparisons]

    def summary(self) -> str:
        lines = [
            f"{self.metric}: baseline={self.baseline} "
            f"(alpha={self.alpha}, correction={self.correction})"
        ]
        for comparison in self.comparisons:
            verdict = "significant" if comparison.significant else "not significant"
            lines.append(
                f"  {comparison.candidate}: Δ={comparison.mean_difference:+.4f} "
                f"CI=[{comparison.ci_lower:+.4f}, {comparison.ci_upper:+.4f}] "
                f"p={comparison.p_value:.4g} adj={comparison.adjusted_p_value:.4g} "
                f"d_z={comparison.effect_size:+.2f} ({verdict})"
            )
        return "\n".join(lines)


def paired_difference_statistics(
    baseline: np.ndarray | list[float],
    candidate: np.ndarray | list[float],
    confidence: float = 0.95,
    bootstrap_repetitions: int = 5000,
    seed: int | None = 0,
) -> dict[str, float]:
    """Paired difference statistics: candidate minus baseline."""

    a = np.asarray(baseline, dtype=float).ravel()
    b = np.asarray(candidate, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"paired arrays must have the same shape, got {a.shape} and {b.shape}")
    if a.size < 2:
        raise ValueError("paired comparison requires at least two pairs")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    differences = b - a
    finite = differences[np.isfinite(differences)]
    if finite.size < 2:
        raise ValueError("not enough finite paired differences")

    mean_difference = float(np.mean(finite))
    standard_deviation = float(np.std(finite, ddof=1))
    if standard_deviation > 0:
        effect_size = float(mean_difference / standard_deviation)
    else:
        effect_size = 0.0 if mean_difference == 0 else float("inf")
    if standard_deviation == 0:
        p_value = 1.0 if mean_difference == 0 else 0.0
    else:
        try:
            from scipy import stats

            result = stats.ttest_1samp(finite, 0.0)
            p_value = float(result.pvalue)
        except Exception:  # pragma: no cover - scipy is a declared dependency
            p_value = float("nan")

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, finite.size, size=(bootstrap_repetitions, finite.size))
    bootstrap_means = finite[indices].mean(axis=1)
    alpha = 1.0 - confidence
    lower = float(np.quantile(bootstrap_means, alpha / 2))
    upper = float(np.quantile(bootstrap_means, 1 - alpha / 2))
    return {
        "mean_difference": mean_difference,
        "ci_lower": lower,
        "ci_upper": upper,
        "p_value": p_value,
        "effect_size": effect_size,
        "n_pairs": int(finite.size),
        "baseline_mean": float(np.mean(a[np.isfinite(differences)])),
        "candidate_mean": float(np.mean(b[np.isfinite(differences)])),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm step-down correction; returns adjusted p-values in input order."""

    if not p_values:
        return []
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        candidate = (total - rank) * values[index]
        running = max(running, min(1.0, candidate))
        adjusted[index] = running
    return adjusted.tolist()


def _model_values(results, model: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    runs = [run for run in results.runs if run.model == model]
    if not runs:
        raise ValueError(f"model {model!r} has no runs")
    seeds = np.array([run.seed for run in runs])
    values = np.array([run.metrics.get(metric, np.nan) for run in runs], dtype=float)
    finite = np.isfinite(values)
    return seeds[finite], values[finite]


def compare_models(
    results,
    baseline_model: str,
    metrics: list[str] | None = None,
    alpha: float = 0.05,
    correction: str = "holm",
    bootstrap_repetitions: int = 5000,
    seed: int | None = 0,
) -> dict[str, StatisticalComparison]:
    """Compare every other model to a baseline on paired seeds."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if correction not in {"holm", "none"}:
        raise ValueError("correction must be 'holm' or 'none'")
    models = sorted({run.model for run in results.runs})
    if baseline_model not in models:
        raise ValueError(f"baseline model {baseline_model!r} is not in the results")
    metric_names = metrics or list(results.metric_names)
    output: dict[str, StatisticalComparison] = {}

    for metric in metric_names:
        comparisons: list[ModelComparison] = []
        for candidate in models:
            if candidate == baseline_model:
                continue
            baseline_seeds, baseline_values = _model_values(results, baseline_model, metric)
            candidate_seeds, candidate_values = _model_values(results, candidate, metric)
            shared = np.intersect1d(baseline_seeds, candidate_seeds)
            if shared.size < 2:
                continue
            baseline_map = dict(zip(baseline_seeds.tolist(), baseline_values.tolist(), strict=True))
            candidate_map = dict(
                zip(candidate_seeds.tolist(), candidate_values.tolist(), strict=True)
            )
            stats = paired_difference_statistics(
                [baseline_map[value] for value in shared],
                [candidate_map[value] for value in shared],
                bootstrap_repetitions=bootstrap_repetitions,
                seed=seed,
            )
            comparisons.append(
                ModelComparison(
                    metric=metric,
                    baseline=baseline_model,
                    candidate=candidate,
                    baseline_mean=stats["baseline_mean"],
                    candidate_mean=stats["candidate_mean"],
                    mean_difference=stats["mean_difference"],
                    ci_lower=stats["ci_lower"],
                    ci_upper=stats["ci_upper"],
                    p_value=stats["p_value"],
                    adjusted_p_value=stats["p_value"],
                    effect_size=stats["effect_size"],
                    n_pairs=stats["n_pairs"],
                    alpha=alpha,
                    significant=False,
                )
            )
        p_values = [comparison.p_value for comparison in comparisons]
        adjusted = holm_bonferroni(p_values) if correction == "holm" else p_values
        for comparison, adjusted_p in zip(comparisons, adjusted, strict=True):
            comparison.adjusted_p_value = adjusted_p
            comparison.significant = bool(adjusted_p < alpha)
        notes = [
            "Comparisons are paired by seed and require the same seed schedule for each model.",
            "Significance is statistical, not evidence of practical importance.",
        ]
        if len(comparisons) < 2:
            notes.append("No correction is meaningful with fewer than two comparisons.")
        output[metric] = StatisticalComparison(
            metric=metric,
            baseline=baseline_model,
            comparisons=comparisons,
            alpha=alpha,
            correction=correction,
            notes=notes,
        )
    return output
