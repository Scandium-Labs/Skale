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
]
