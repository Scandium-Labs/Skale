"""Comparative benchmarking engine."""

from .reports import render_html, render_markdown
from .runner import Benchmark, BenchmarkResults, ModelRun, default_metrics
from .statistics import (
    ModelComparison,
    StatisticalComparison,
    compare_models,
    holm_bonferroni,
    paired_difference_statistics,
)
from .suite import (
    BenchmarkCase,
    BenchmarkProtocol,
    BenchmarkSuite,
    CaseResult,
    MetricSpec,
    SuiteRun,
    describe_model,
    exact_match_scorer,
    label_accuracy_scorer,
    load_run,
    run_suite,
)

__all__ = [
    "Benchmark",
    "BenchmarkResults",
    "ModelRun",
    "default_metrics",
    "render_html",
    "render_markdown",
    "ModelComparison",
    "StatisticalComparison",
    "compare_models",
    "holm_bonferroni",
    "paired_difference_statistics",
    "MetricSpec",
    "BenchmarkProtocol",
    "BenchmarkCase",
    "BenchmarkSuite",
    "CaseResult",
    "SuiteRun",
    "run_suite",
    "load_run",
    "exact_match_scorer",
    "label_accuracy_scorer",
    "describe_model",
]
