"""Benchmark pipeline comparison against scikit-learn.

Skipped when the optional ``reference`` extra is not installed.
"""

from __future__ import annotations

import numpy as np
import pytest

sklearn_linear = pytest.importorskip("sklearn.linear_model")

from skale.benchmarking import Benchmark
from skale.data import make_blobs
from skale.models import LogisticRegression


def test_benchmark_reference_pipeline():
    dataset = make_blobs(n_samples=300, centers=2, cluster_std=2.0, seed=3)
    results = Benchmark(
        dataset=dataset,
        models=[
            (
                "skale-logistic",
                lambda: LogisticRegression(learning_rate=0.5, epochs=400),
            ),
            (
                "sklearn-logistic",
                lambda: sklearn_linear.LogisticRegression(max_iter=1000),
            ),
        ],
        repetitions=5,
        task="classification",
        split_strategy="resample",
        measure_memory=False,
    ).run()

    assert results.protocol["split_strategy"] == "resample"
    assert results.protocol["split_reused_across_repetitions"] is False
    for run in results.runs:
        assert np.isfinite(run.metrics["accuracy"])

    with pytest.warns(RuntimeWarning, match="fewer than 10 pairs"):
        comparison = results.statistical_compare(
            "skale-logistic",
            metrics=["accuracy"],
        )
    row = comparison["accuracy"].comparisons[0]
    assert row.candidate == "sklearn-logistic"
    assert row.n_pairs == 5
    assert np.isfinite(row.ci_lower) and np.isfinite(row.ci_upper)
    assert 0.0 <= row.p_value <= 1.0
    assert row.ci_method == "Nadeau-Bengio corrected t interval"
