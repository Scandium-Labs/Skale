"""Statistical benchmark comparison tests."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.benchmarking import (
    BenchmarkResults,
    ModelRun,
    holm_bonferroni,
    paired_difference_statistics,
)


def make_results() -> BenchmarkResults:
    runs = []
    baseline = {0: 0.80, 1: 0.82, 2: 0.81}
    candidate = {0: 0.85, 1: 0.86, 2: 0.84}
    for repetition, seed in enumerate([10, 11, 12]):
        runs.append(
            ModelRun(
                model="baseline",
                repetition=repetition,
                seed=seed,
                metrics={"accuracy": baseline[repetition]},
                train_seconds=0.01,
                predict_seconds=0.001,
            )
        )
        runs.append(
            ModelRun(
                model="candidate",
                repetition=repetition,
                seed=seed,
                metrics={"accuracy": candidate[repetition]},
                train_seconds=0.02,
                predict_seconds=0.002,
            )
        )
    return BenchmarkResults(
        runs=runs,
        metric_names=["accuracy"],
        dataset_name="synthetic",
        repetitions=3,
        protocol={"same_split_for_all_models": True},
    )


def test_paired_difference_statistics_positive_shift():
    stats = paired_difference_statistics([0.8, 0.82, 0.81], [0.85, 0.86, 0.84])
    assert stats["mean_difference"] == pytest.approx(0.04)
    assert stats["ci_lower"] <= stats["mean_difference"] <= stats["ci_upper"]
    assert 0.0 <= stats["p_value"] <= 1.0
    assert stats["n_pairs"] == 3


def test_paired_difference_identical_and_constant():
    identical = paired_difference_statistics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert identical["mean_difference"] == 0.0
    assert identical["p_value"] == 1.0
    assert identical["effect_size"] == 0.0

    constant = paired_difference_statistics([1.0, 2.0], [2.0, 3.0])
    assert constant["mean_difference"] == pytest.approx(1.0)
    assert constant["p_value"] == 0.0
    assert np.isinf(constant["effect_size"])


def test_paired_difference_validation():
    with pytest.raises(ValueError):
        paired_difference_statistics([1.0], [2.0])
    with pytest.raises(ValueError):
        paired_difference_statistics([1.0, 2.0], [1.0])


def test_holm_bonferroni_known_values():
    adjusted = holm_bonferroni([0.01, 0.04, 0.03])
    assert adjusted[0] == pytest.approx(0.03)
    assert adjusted[1] == pytest.approx(0.06)
    assert adjusted[2] == pytest.approx(0.06)
    assert holm_bonferroni([]) == []


def test_statistical_compare_pairs_by_seed():
    comparison = make_results().statistical_compare("baseline", metrics=["accuracy"])
    assert set(comparison) == {"accuracy"}
    metric = comparison["accuracy"]
    assert len(metric.comparisons) == 1
    row = metric.comparisons[0]
    assert row.candidate == "candidate"
    assert row.n_pairs == 3
    assert row.mean_difference == pytest.approx(0.04)
    assert 0.0 <= row.adjusted_p_value <= 1.0
    assert "baseline" in metric.summary()
    assert metric.table()[0]["metric"] == "accuracy"


def test_statistical_compare_rejects_unknown_baseline():
    with pytest.raises(ValueError):
        make_results().statistical_compare("missing")


def test_timing_summary_percentiles():
    summary = make_results().timing_summary()
    assert summary["candidate"]["train_mean_ms"] == pytest.approx(20.0)
    assert summary["candidate"]["train_p95_ms"] >= 20.0
    assert summary["baseline"]["n_runs"] == 3


def test_report_includes_statistical_section(tmp_path):
    results = make_results()
    path = results.report(tmp_path / "report.md", baseline_model="baseline")
    text = path.read_text()
    assert "Statistical comparison" in text
    assert "candidate" in text
    assert "Holm" in text
