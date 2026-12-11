"""Unit tests for the benchmarking engine."""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pytest

from research_workbench.benchmarking import Benchmark, default_metrics
from research_workbench.data import make_blobs, make_regression
from research_workbench.models import LinearRegression, LogisticRegression


class SlowEstimator:
    """Small estimator with a measurable fit time and a memory allocation."""

    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed
        self.mean_ = 0.0
        self.buffer = np.zeros(1)

    def fit(self, X, y):
        deadline = time.perf_counter() + 0.01
        while time.perf_counter() < deadline:
            pass
        self.mean_ = float(np.mean(y))
        self.buffer = np.zeros(20_000)
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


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


def test_timed_fit_is_not_traced(monkeypatch):
    dataset = make_regression(n_samples=40, n_features=2, noise=0.1, seed=0)
    benchmark = Benchmark(
        dataset=dataset,
        models=[("slow", SlowEstimator)],
        repetitions=1,
        task="regression",
        measure_memory=True,
    )

    def fail_start():
        raise AssertionError("tracemalloc must not run during the timed fit")

    monkeypatch.setattr(tracemalloc, "start", fail_start)
    benchmark._fit_once(SlowEstimator, benchmark.seed)


def test_memory_measurement_does_not_inflate_timings():
    dataset = make_regression(n_samples=60, n_features=2, noise=0.1, seed=0)
    common = {
        "dataset": dataset,
        "models": [("slow", SlowEstimator)],
        "repetitions": 5,
        "warmup": 0,
        "task": "regression",
    }
    untraced = Benchmark(**common, measure_memory=False).run()
    traced = Benchmark(**common, measure_memory=True).run()

    # The minimum is less sensitive to scheduler noise than the median. The
    # deterministic tracing test above is the authoritative regression guard;
    # this test catches gross timing inflation from tracing the fit.
    untraced_min = float(np.min([run.train_seconds for run in untraced.runs]))
    traced_min = float(np.min([run.train_seconds for run in traced.runs]))
    ratio = traced_min / untraced_min
    assert 0.5 <= ratio <= 1.5, (untraced_min, traced_min)
    assert all(run.peak_memory_mb is None for run in untraced.runs)
    assert all(run.peak_memory_mb is not None for run in traced.runs)


def test_resample_split_changes_across_repetitions():
    from research_workbench.experiments.reproducibility import dataset_hash

    dataset = make_regression(n_samples=80, n_features=2, noise=0.1, seed=0)
    benchmark = Benchmark(
        dataset=dataset,
        models=[("linear", lambda: LinearRegression())],
        repetitions=2,
        split_strategy="resample",
        task="regression",
        measure_memory=False,
    )
    first = benchmark._split_for(0)
    second = benchmark._split_for(1)
    assert dataset_hash(first[1].X, first[1].y) != dataset_hash(second[1].X, second[1].y)
    results = benchmark.run()
    assert results.protocol["split_strategy"] == "resample"
    assert results.protocol["split_reused_across_repetitions"] is False


def test_kfold_split_uses_each_fold():
    dataset = make_regression(n_samples=60, n_features=2, noise=0.1, seed=0)
    benchmark = Benchmark(
        dataset=dataset,
        models=[("linear", lambda: LinearRegression())],
        repetitions=3,
        split_strategy="kfold",
        n_splits=3,
        task="regression",
        measure_memory=False,
    )
    hashes = {
        tuple(sorted(benchmark._split_for(index)[1].X[:, 0].round(8).tolist()))
        for index in range(3)
    }
    assert len(hashes) == 3
    assert benchmark.run().protocol["n_splits"] == 3


def test_metric_failures_raise_by_default(tmp_path):
    dataset = make_regression(n_samples=40, n_features=2, noise=0.1, seed=0)

    def broken_metric(y_true, y_pred):
        raise RuntimeError("metric exploded")

    benchmark = Benchmark(
        dataset=dataset,
        models=[("linear", lambda: LinearRegression())],
        metrics={"broken": broken_metric},
        repetitions=1,
        task="regression",
        measure_memory=False,
    )
    with pytest.raises(RuntimeError, match="metric exploded"):
        benchmark.run()

    tolerant = Benchmark(
        dataset=dataset,
        models=[("linear", lambda: LinearRegression())],
        metrics={"broken": broken_metric},
        repetitions=1,
        task="regression",
        measure_memory=False,
        on_metric_error="nan",
    )
    with pytest.warns(RuntimeWarning, match="metric broken failed"):
        results = tolerant.run()
    assert np.isnan(results.runs[0].metrics["broken"])


def test_task_can_be_declared_explicitly():
    dataset = make_regression(n_samples=50, n_features=2, noise=0.1, seed=0)
    benchmark = Benchmark(
        dataset=dataset,
        models=[("linear", lambda: LinearRegression())],
        repetitions=1,
        task="regression",
        measure_memory=False,
    )
    assert benchmark.task == "regression"
    assert benchmark.run().protocol["task"] == "regression"


class SeedAwareEstimator:
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        self.offset_ = float(np.random.default_rng(self.seed).normal(scale=1e-6))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_ + self.offset_)


def test_seed_ignoring_factory_warns_and_is_recorded():
    dataset = make_regression(n_samples=40, n_features=2, noise=0.1, seed=0)
    benchmark = Benchmark(
        dataset=dataset,
        models=[("fixed", lambda: SeedAwareEstimator(seed=7))],
        repetitions=2,
        task="regression",
        measure_memory=False,
    )
    with pytest.warns(RuntimeWarning, match="does not accept a seed"):
        results = benchmark.run()
    assert results.protocol["seed_sensitive"]["fixed"] is False
    assert "Seed-insensitive models" in results.compare()

    aware = Benchmark(
        dataset=dataset,
        models=[("aware", SeedAwareEstimator)],
        repetitions=2,
        task="regression",
        measure_memory=False,
    ).run()
    assert aware.protocol["seed_sensitive"]["aware"] is True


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
