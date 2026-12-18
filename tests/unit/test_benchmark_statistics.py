"""Statistical benchmark comparison tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from research_workbench.benchmarking import (
    BenchmarkResults,
    ModelRun,
    holm_bonferroni,
    paired_difference_statistics,
)
from research_workbench.reporting import render_json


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
    assert np.isnan(identical["p_value"])
    assert np.isnan(identical["effect_size"])
    assert identical["degenerate"] is True

    constant = paired_difference_statistics([1.0, 2.0], [2.0, 3.0])
    assert constant["mean_difference"] == pytest.approx(1.0)
    assert np.isnan(constant["p_value"])
    assert np.isnan(constant["effect_size"])
    assert constant["degenerate"] is True
    assert constant["ci_lower"] == constant["ci_upper"] == 1.0


def test_small_samples_use_a_t_interval_and_warn():
    with pytest.warns(RuntimeWarning, match="fewer than 10 pairs"):
        stats = paired_difference_statistics([0.8, 0.82, 0.81], [0.85, 0.86, 0.84])
    assert stats["ci_method"] == "paired t interval"
    assert stats["variance_correction"] == "none"
    assert stats["ci_lower"] < stats["mean_difference"] < stats["ci_upper"]
    assert stats["notes"]


def test_large_samples_use_bca_bootstrap():
    rng = np.random.default_rng(10)
    baseline = rng.normal(size=40)
    candidate = baseline + 0.5 + rng.normal(scale=0.1, size=40)
    stats = paired_difference_statistics(baseline, candidate, bootstrap_repetitions=200, seed=1)
    assert stats["ci_method"] == "BCa bootstrap interval"
    assert stats["ci_lower"] < stats["mean_difference"] < stats["ci_upper"]


def test_degenerate_zero_variance_is_flagged():
    stats = paired_difference_statistics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert any("Zero variance" in note for note in stats["notes"])
    assert stats["ci_lower"] == stats["ci_upper"] == 0.0
    assert stats["degenerate"] is True
    assert np.isnan(stats["p_value"])
    assert np.isnan(stats["effect_size"])


def test_nadeau_bengio_correction_widens_the_interval():
    baseline = np.array([0.80, 0.82, 0.81, 0.83, 0.80])
    candidate = baseline + np.array([0.02, 0.03, 0.01, 0.04, 0.02])
    plain = paired_difference_statistics(baseline, candidate, variance_correction="none")
    corrected = paired_difference_statistics(
        baseline,
        candidate,
        variance_correction="nadeau-bengio",
        n_train=80,
        n_test=20,
    )
    assert corrected["variance_correction"] == "nadeau-bengio"
    assert corrected["ci_upper"] - corrected["ci_lower"] > (plain["ci_upper"] - plain["ci_lower"])
    with pytest.raises(ValueError, match="requires n_train"):
        paired_difference_statistics(baseline, candidate, variance_correction="nadeau-bengio")


def test_non_finite_pairs_raise_by_default_and_omit_explicitly():
    with pytest.raises(ValueError, match="non-finite"):
        paired_difference_statistics([1.0, 2.0, np.nan], [2.0, 3.0, 4.0])
    with pytest.warns(RuntimeWarning, match="dropped 1 non-finite"):
        stats = paired_difference_statistics(
            [1.0, 2.0, np.nan],
            [2.0, 3.0, 4.0],
            nan_policy="omit",
        )
    assert stats["n_dropped"] == 1
    assert stats["n_pairs"] == 2
    assert any("non-finite pair" in note for note in stats["notes"])


def test_constant_nonzero_difference_is_degenerate():
    with pytest.warns(RuntimeWarning, match="fewer than 10 pairs"):
        stats = paired_difference_statistics([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    assert stats["degenerate"] is True
    assert np.isnan(stats["p_value"])
    assert np.isnan(stats["effect_size"])
    assert stats["ci_lower"] == stats["ci_upper"] == 1.0


def test_statistical_compare_nan_policy():
    results = make_results()
    results.runs[1].metrics["accuracy"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        results.statistical_compare("baseline", metrics=["accuracy"])
    with pytest.warns(RuntimeWarning, match="dropped 1 non-finite"):
        comparison = results.statistical_compare(
            "baseline",
            metrics=["accuracy"],
            nan_policy="omit",
        )
    row = comparison["accuracy"].comparisons[0]
    assert row.n_dropped == 1
    assert row.n_pairs == 2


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


def test_duplicate_seeds_are_rejected():
    results = make_results()
    results.runs[3].seed = results.runs[1].seed
    with pytest.raises(ValueError, match="duplicate seed"):
        results.statistical_compare("baseline", metrics=["accuracy"])


def test_skipped_candidate_is_reported_in_notes():
    results = make_results()
    results.runs = [run for run in results.runs if run.model != "candidate"]
    results.runs.append(
        ModelRun(
            model="candidate",
            repetition=0,
            seed=99,
            metrics={"accuracy": 0.5},
            train_seconds=0.0,
            predict_seconds=0.0,
        )
    )
    comparison = results.statistical_compare("baseline", metrics=["accuracy"])
    assert comparison["accuracy"].comparisons == []
    assert any("skipped" in note for note in comparison["accuracy"].notes)


def test_holm_family_spans_all_metrics_and_candidates():
    results = make_results()
    for run in results.runs:
        run.metrics["macro_f1"] = run.metrics["accuracy"] - 0.01
    comparison = results.statistical_compare("baseline")
    rows = [row for metric in comparison.values() for row in metric.comparisons]
    expected = holm_bonferroni([row.p_value for row in rows])
    assert [row.adjusted_p_value for row in rows] == pytest.approx(expected)
    assert all(metric.family == "all" for metric in comparison.values())


def test_ci_coverage_under_null():
    import warnings

    rng = np.random.default_rng(2024)
    for n_pairs, simulations in ((5, 300), (10, 300), (30, 300)):
        hits = 0
        for _ in range(simulations):
            baseline = rng.normal(size=n_pairs)
            candidate = rng.normal(size=n_pairs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                stats = paired_difference_statistics(
                    baseline,
                    candidate,
                    bootstrap_repetitions=400,
                )
            hits += int(stats["ci_lower"] <= 0.0 <= stats["ci_upper"])
        coverage = hits / simulations
        # Monte Carlo error at 300 simulations is about 1.3 percentage points.
        assert 0.87 <= coverage <= 0.99, (n_pairs, coverage)


def test_type_one_error_under_holm_is_bounded():
    rng = np.random.default_rng(7)
    rejections = 0
    simulations = 200
    for _ in range(simulations):
        baseline = rng.normal(size=10)
        p_values = [
            paired_difference_statistics(baseline, rng.normal(size=10))["p_value"] for _ in range(4)
        ]
        rejections += int(any(value < 0.05 for value in holm_bonferroni(p_values)))
    assert rejections / simulations <= 0.08


def test_non_finite_values_are_sanitised_in_json():
    text = render_json({"nan": float("nan"), "inf": float("inf"), "value": 1.5})
    assert "NaN" not in text and "Infinity" not in text
    payload = json.loads(text)
    assert payload == {"nan": None, "inf": None, "value": 1.5}


def test_report_includes_statistical_section(tmp_path):
    results = make_results()
    path = results.report(tmp_path / "report.md", baseline_model="baseline")
    text = path.read_text()
    assert "Statistical comparison" in text
    assert "candidate" in text
    assert "Holm" in text
