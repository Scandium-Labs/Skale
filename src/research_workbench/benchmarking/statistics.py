"""Paired statistical comparisons for benchmark results.

The default comparison is a paired bootstrap confidence interval plus a paired
t-test and a paired effect size (Cohen's d_z).  Multiple model comparisons within
one metric are corrected with Holm–Bonferroni by default.

Assumptions and limits are explicit: samples must be paired by seed, the number
of pairs is usually small, and a significant difference is not automatically
practically important.
"""

from __future__ import annotations

import warnings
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
    method: str = "paired t interval + paired t-test"
    ci_method: str = "paired t interval"
    notes: list[str] = field(default_factory=list)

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
            "ci_method": self.ci_method,
            "notes": list(self.notes),
        }


@dataclass(slots=True)
class StatisticalComparison:
    metric: str
    baseline: str
    comparisons: list[ModelComparison]
    alpha: float = 0.05
    correction: str = "holm"
    family: str = "all"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "baseline": self.baseline,
            "alpha": self.alpha,
            "correction": self.correction,
            "family": self.family,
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


def _t_interval(
    mean_difference: float,
    standard_deviation: float,
    n_pairs: int,
    confidence: float,
    correction_factor: float,
) -> tuple[float, float, float]:
    """Return ``(lower, upper, p_value)`` for a paired t distribution."""

    from scipy import stats

    standard_error = standard_deviation * np.sqrt(correction_factor)
    if standard_error == 0:
        return mean_difference, mean_difference, 1.0 if mean_difference == 0 else 0.0
    critical = float(stats.t.ppf(0.5 + confidence / 2, n_pairs - 1))
    statistic = mean_difference / standard_error
    p_value = float(2 * stats.t.sf(abs(statistic), n_pairs - 1))
    return (
        mean_difference - critical * standard_error,
        mean_difference + critical * standard_error,
        p_value,
    )


def _bca_interval(
    finite: np.ndarray,
    confidence: float,
    bootstrap_repetitions: int,
    seed: int | None,
) -> tuple[float, float]:
    """Bias-corrected accelerated bootstrap interval for the mean difference."""

    from scipy import stats

    result = stats.bootstrap(
        (finite,),
        np.mean,
        confidence_level=confidence,
        n_resamples=bootstrap_repetitions,
        method="BCa",
        random_state=np.random.default_rng(seed),
    )
    return (
        float(result.confidence_interval.low),
        float(result.confidence_interval.high),
    )


def paired_difference_statistics(
    baseline: np.ndarray | list[float],
    candidate: np.ndarray | list[float],
    confidence: float = 0.95,
    bootstrap_repetitions: int = 5000,
    seed: int | None = 0,
    *,
    n_train: int | None = None,
    n_test: int | None = None,
    variance_correction: str = "auto",
) -> dict[str, Any]:
    """Paired difference statistics: candidate minus baseline.

    With fewer than 30 pairs the confidence interval uses a t distribution,
    which is calibrated for small samples. Larger samples use a BCa bootstrap.
    For resampled or cross-validated results, pass ``n_train`` and ``n_test``
    and select ``variance_correction="nadeau-bengio"``; the interval and p-value
    then use the Nadeau–Bengio corrected variance.
    """

    a = np.asarray(baseline, dtype=float).ravel()
    b = np.asarray(candidate, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"paired arrays must have the same shape, got {a.shape} and {b.shape}")
    if a.size < 2:
        raise ValueError("paired comparison requires at least two pairs")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if bootstrap_repetitions < 1:
        raise ValueError("bootstrap_repetitions must be positive")
    if variance_correction not in {"auto", "none", "nadeau-bengio"}:
        raise ValueError("variance_correction must be 'auto', 'none' or 'nadeau-bengio'")
    if n_train is not None and int(n_train) < 1:
        raise ValueError("n_train must be positive")
    if n_test is not None and int(n_test) < 1:
        raise ValueError("n_test must be positive")
    if variance_correction == "nadeau-bengio" and (n_train is None or n_test is None):
        raise ValueError("Nadeau-Bengio correction requires n_train and n_test")

    differences = b - a
    finite_mask = np.isfinite(differences)
    finite = differences[finite_mask]
    if finite.size < 2:
        raise ValueError("not enough finite paired differences")
    n_pairs = int(finite.size)

    mean_difference = float(np.mean(finite))
    standard_deviation = float(np.std(finite, ddof=1))
    if standard_deviation > 0:
        effect_size = float(mean_difference / standard_deviation)
    else:
        effect_size = 0.0 if mean_difference == 0 else float("inf")

    resolved_correction = variance_correction
    if resolved_correction == "auto":
        resolved_correction = (
            "nadeau-bengio" if n_train is not None and n_test is not None else "none"
        )

    notes: list[str] = []
    alpha = 1.0 - confidence
    if n_pairs < 10:
        warnings.warn(
            "CI based on fewer than 10 pairs is unreliable; increase repetitions "
            "or use repeated resampling.",
            RuntimeWarning,
            stacklevel=2,
        )
        notes.append(f"Only {n_pairs} pairs; the interval is unstable.")

    if standard_deviation == 0:
        lower = upper = mean_difference
        p_value = 1.0 if mean_difference == 0 else 0.0
        ci_method = "degenerate interval"
        notes.append("Zero variance across pairs; the comparison is uninformative for this model.")
    else:
        if resolved_correction == "nadeau-bengio":
            assert n_train is not None and n_test is not None
            correction_factor = 1.0 / n_pairs + float(n_test) / float(n_train)
            lower, upper, p_value = _t_interval(
                mean_difference,
                standard_deviation,
                n_pairs,
                confidence,
                correction_factor,
            )
            ci_method = "Nadeau-Bengio corrected t interval"
        elif n_pairs < 30:
            lower, upper, p_value = _t_interval(
                mean_difference,
                standard_deviation,
                n_pairs,
                confidence,
                1.0 / n_pairs,
            )
            ci_method = "paired t interval"
        else:
            try:
                lower, upper = _bca_interval(finite, confidence, bootstrap_repetitions, seed)
                ci_method = "BCa bootstrap interval"
            except (ValueError, FloatingPointError):
                rng = np.random.default_rng(seed)
                indices = rng.integers(0, n_pairs, size=(bootstrap_repetitions, n_pairs))
                bootstrap_means = finite[indices].mean(axis=1)
                lower = float(np.quantile(bootstrap_means, alpha / 2))
                upper = float(np.quantile(bootstrap_means, 1 - alpha / 2))
                ci_method = "percentile bootstrap interval"
            from scipy import stats

            statistic = mean_difference / (standard_deviation / np.sqrt(n_pairs))
            p_value = float(2 * stats.t.sf(abs(statistic), n_pairs - 1))

    return {
        "mean_difference": mean_difference,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "p_value": float(p_value),
        "effect_size": effect_size,
        "n_pairs": n_pairs,
        "baseline_mean": float(np.mean(a[finite_mask])),
        "candidate_mean": float(np.mean(b[finite_mask])),
        "ci_method": ci_method,
        "variance_correction": resolved_correction,
        "notes": notes,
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
    if len(set(seeds.tolist())) != seeds.size:
        duplicates = sorted(
            int(seed) for seed in set(seeds.tolist()) if list(seeds.tolist()).count(seed) > 1
        )
        raise ValueError(
            f"model {model!r} has duplicate seed(s) {duplicates}; "
            "repetitions must use distinct seeds"
        )
    values = np.array([run.metrics.get(metric, np.nan) for run in runs], dtype=float)
    finite = np.isfinite(values)
    return seeds[finite], values[finite]


def _protocol_sizes(results) -> tuple[int | None, int | None]:
    protocol = getattr(results, "protocol", {}) or {}
    try:
        n_train = int(protocol["n_train"]) if protocol.get("n_train") is not None else None
        n_test = int(protocol["n_test"]) if protocol.get("n_test") is not None else None
    except (TypeError, ValueError):
        return None, None
    if n_train is not None and n_train < 1:
        n_train = None
    if n_test is not None and n_test < 1:
        n_test = None
    return n_train, n_test


def compare_models(
    results,
    baseline_model: str,
    metrics: list[str] | None = None,
    alpha: float = 0.05,
    correction: str = "holm",
    bootstrap_repetitions: int = 5000,
    seed: int | None = 0,
    *,
    family: str = "all",
    variance_correction: str = "auto",
) -> dict[str, StatisticalComparison]:
    """Compare every other model to a baseline on paired seeds.

    ``family`` controls the Holm correction: ``"all"`` adjusts across every
    metric/candidate test in the comparison, ``"metric"`` adjusts within each
    metric. ``variance_correction="auto"`` applies the Nadeau–Bengio correction
    when the benchmark used resampled or k-fold splits.
    """

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if correction not in {"holm", "none"}:
        raise ValueError("correction must be 'holm' or 'none'")
    if family not in {"all", "metric"}:
        raise ValueError("family must be 'all' or 'metric'")
    if variance_correction not in {"auto", "none", "nadeau-bengio"}:
        raise ValueError("variance_correction must be 'auto', 'none' or 'nadeau-bengio'")
    models = sorted({run.model for run in results.runs})
    if baseline_model not in models:
        raise ValueError(f"baseline model {baseline_model!r} is not in the results")
    metric_names = metrics or list(results.metric_names)
    protocol = getattr(results, "protocol", {}) or {}
    split_strategy = str(protocol.get("split_strategy", "fixed"))
    n_train, n_test = _protocol_sizes(results)
    resolved_correction = variance_correction
    if resolved_correction == "auto":
        resolved_correction = (
            "nadeau-bengio"
            if split_strategy in {"resample", "kfold"}
            and n_train is not None
            and n_test is not None
            else "none"
        )
    output: dict[str, StatisticalComparison] = {}
    all_comparisons: list[ModelComparison] = []

    for metric in metric_names:
        comparisons: list[ModelComparison] = []
        notes: list[str] = [
            "Comparisons are paired by seed and require the same seed schedule for each model.",
            "Significance is statistical, not evidence of practical importance.",
        ]
        if split_strategy == "fixed":
            notes.append(
                "The train/test split is fixed across repetitions; intervals describe "
                "seed variance only, not test-set sampling variance."
            )
        elif resolved_correction == "nadeau-bengio":
            notes.append(
                "Resampled splits share training data; the Nadeau-Bengio correction "
                "inflates the variance before computing the interval and p-value."
            )
        for candidate in models:
            if candidate == baseline_model:
                continue
            baseline_seeds, baseline_values = _model_values(results, baseline_model, metric)
            candidate_seeds, candidate_values = _model_values(results, candidate, metric)
            shared = np.intersect1d(baseline_seeds, candidate_seeds)
            if shared.size < 2:
                notes.append(
                    f"{candidate} skipped: only {shared.size} shared finite seed(s) "
                    "with the baseline."
                )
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
                n_train=n_train,
                n_test=n_test,
                variance_correction=resolved_correction,
            )
            comparison = ModelComparison(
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
                method=f"{stats['ci_method']} + paired t-test",
                ci_method=stats["ci_method"],
                notes=list(stats["notes"]),
            )
            comparisons.append(comparison)
            all_comparisons.append(comparison)
            notes.extend(stats["notes"])
        if len(comparisons) < 2:
            notes.append("No correction is meaningful with fewer than two comparisons.")
        output[metric] = StatisticalComparison(
            metric=metric,
            baseline=baseline_model,
            comparisons=comparisons,
            alpha=alpha,
            correction=correction,
            family=family,
            notes=notes,
        )

    if correction == "holm" and family == "all":
        adjusted = holm_bonferroni([comparison.p_value for comparison in all_comparisons])
        for comparison, adjusted_p in zip(all_comparisons, adjusted, strict=True):
            comparison.adjusted_p_value = adjusted_p
            comparison.significant = bool(adjusted_p < alpha)
        for metric_comparison in output.values():
            metric_comparison.notes.append(
                "Holm correction was applied across the full metric and candidate family."
            )
    elif correction == "holm":
        for metric_comparison in output.values():
            adjusted = holm_bonferroni([row.p_value for row in metric_comparison.comparisons])
            for row, adjusted_p in zip(metric_comparison.comparisons, adjusted, strict=True):
                row.adjusted_p_value = adjusted_p
                row.significant = bool(adjusted_p < alpha)
            metric_comparison.notes.append("Holm correction was applied within each metric.")
    else:
        for comparison in all_comparisons:
            comparison.adjusted_p_value = comparison.p_value
            comparison.significant = bool(comparison.p_value < alpha)
    return output
