"""Unit tests for the benchmarking engine."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.benchmarking import Benchmark, default_metrics
from research_workbench.data import make_blobs, make_regression
from research_workbench.models import LinearRegression, LogisticRegression


def test_default_metrics_detects_task_type():
    classification = default_metrics(np.array([0, 1, 0, 1]))
    regression = default_metrics(np.linspace(0, 1, 50))
    assert "accuracy" in classification
    assert "rmse" in regression


def test_benchmark_runs_with_shared_split_and_repetitions():
    dataset = make_blobs(n_samples=240, centers=2, cluster_std=1.0, seed=3)
    benchmark = Benchmark(
        dataset=dataset,
        models=[
            ("logistic-fast", lambda: LogisticRegression(learning_rate=0.5, epochs=150)),
            ("logistic-slow", lambda: LogisticRegression(learning_rate=0.05, epochs=150)),
        ],
        repetitions=2,
        seed=10,
        measure_memory=False,
    )
    results = benchmark.run()
    assert len(results.runs) == 4
    assert results.metric_names == ["accuracy", "macro_f1"]
    assert results.protocol["same_split_for_all_models"] is True
    aggregate = results.aggregate()
    assert set(aggregate) == {"logistic-fast", "logistic-slow"}
    assert 0 <= aggregate["logistic-fast"]["accuracy"]["mean"] <= 1
    assert aggregate["logistic-fast"]["accuracy"]["n"] == 2
    text = results.compare()
    assert "logistic-fast" in text and "accuracy" in text
    assert results.timing()["logistic-fast"]["train_seconds"] >= 0


def test_benchmark_reports_are_written(tmp_path):
    dataset = make_regression(n_samples=120, n_features=2, noise=0.3, seed=0)
    results = Benchmark(
        dataset=dataset,
        models=[
            ("closed", lambda: LinearRegression()),
            ("gd", lambda: LinearRegression(method="gd", learning_rate=0.1, epochs=200)),
        ],
        repetitions=1,
        measure_memory=False,
    ).run()
    html_path = results.report(tmp_path / "report.html")
    md_path = results.report(tmp_path / "report.md")
    assert html_path.exists() and "<html" in html_path.read_text()
    assert md_path.exists() and "Benchmark report" in md_path.read_text()
    assert results.to_dict()["repetitions"] == 1


def test_benchmark_requires_target():
    from research_workbench.data import Dataset

    with pytest.raises(ValueError):
        Benchmark(Dataset(np.zeros((5, 2))), [("model", LinearRegression())])


def test_benchmark_plot_returns_figure():
    import matplotlib.pyplot as plt

    dataset = make_blobs(n_samples=100, centers=2, seed=1)
    results = Benchmark(
        dataset=dataset,
        models=[("logistic", lambda: LogisticRegression(learning_rate=0.5, epochs=50))],
        repetitions=1,
        measure_memory=False,
    ).run()
    figure = results.plot()
    assert figure is not None
    plt.close(figure)
