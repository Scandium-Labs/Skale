# Benchmarking

A benchmark is only useful if the protocol is controlled. The engine enforces the parts that are easy to get wrong.

## Protocol guarantees

1. **One split.** A single train/test split is created once and reused for every model and repetition.
2. **Recorded seeds.** Each repetition uses `base_seed + repetition`; the seed is stored.
3. **Separate timing.** Training and inference are timed independently.
4. **Warm-up excluded.** Warm-up runs are performed but not reported.
5. **Mean ± standard deviation.** Never a single lucky run.
6. **No test-set selection.** Test data is only used for the final measurement.

## Usage

```python
from research_workbench.benchmarking import Benchmark
from research_workbench.data import make_blobs
from research_workbench.models import LogisticRegression

results = Benchmark(
    dataset=make_blobs(n_samples=400, centers=2, seed=3),
    models=[
        ("lr-fast", lambda: LogisticRegression(learning_rate=0.5, epochs=300)),
        ("lr-slow", lambda: LogisticRegression(learning_rate=0.05, epochs=300)),
    ],
    repetitions=5,
    seed=42,
).run()

print(results.compare())
results.report("benchmark.html")
```

Custom metrics:

```python
from research_workbench.evaluation import f1_score, roc_auc_score

results = Benchmark(
    dataset=dataset,
    models=models,
    metrics={
        "macro_f1": lambda y, p: f1_score(y, p, average="macro"),
        "auc": lambda y, p: roc_auc_score(y, p),
    },
    repetitions=3,
).run()
```

## Dimensions to compare

| Dimension | Measurement |
| --- | --- |
| Predictive performance | accuracy, F1, RMSE, R² |
| Training cost | seconds per fit |
| Inference cost | seconds per prediction pass |
| Peak memory | `tracemalloc` peak during fit (optional) |
| Complexity | parameter count |
| Stability | standard deviation across seeds |
| Calibration | Brier score, ECE |
| Robustness | performance under perturbation (separate evaluation) |

Turn memory measurement off when comparing against an implementation that allocates outside Python's allocator.

## Reports

`results.report(path)` writes Markdown or HTML depending on the extension:

```python
results.report("benchmark.md")
results.report("benchmark.html")
```

Every report includes the protocol, the number of rows, the repetition count and a reminder that timing is machine-load sensitive.

## Statistical caution

Mean and standard deviation are descriptive. With few repetitions they do not establish significance. For a real comparison:

1. Hold the protocol fixed.
2. Use enough repetitions to estimate variance.
3. Use a paired test when models see identical splits and samples.
4. Report effect size, not only p-values.
5. Never tune on the test set.

The workbench provides `paired_t_test`, `welch_t_test`, `bootstrap_ci` and `cohens_d` in `research_workbench.evaluation`.

## Statistical comparison (0.5.0)

Aggregates are descriptive. For paired comparisons, use seeds as pairs and report
an interval and effect size, not only a p-value.

```python
comparison = results.statistical_compare(
    baseline_model="logistic-fast",
    metrics=["accuracy"],
    alpha=0.05,
    correction="holm",
)
print(comparison["accuracy"].summary())

results.report("benchmark.html", baseline_model="logistic-fast")
```

What is computed for each candidate:

- mean paired difference (candidate − baseline);
- bootstrap percentile confidence interval for that difference;
- paired t-test p-value;
- paired effect size `d_z = mean(difference) / std(difference)`;
- Holm–Bonferroni adjusted p-value across candidates within the same metric.

Requirements and limits:

- models must share the same seed schedule; comparisons are matched by seed;
- at least two paired runs are required;
- small repetition counts give wide intervals and unstable p-values;
- correction is applied within one metric, not across unrelated metrics;
- statistical significance is **not** practical importance;
- test data must not be reused for model selection.

## Timing distributions

`results.timing_summary()` reports mean, median and p95 for fitting and inference,
plus mean peak memory where measured. The text report shows median and p95 rather
than a single wall-clock number. Timing remains sensitive to machine load.

## Protocol metadata

Every result stores:

- train/test dataset hashes;
- split sizes and test fraction;
- seed, repetitions and warm-up policy;
- metric callable names;
- environment snapshot (Python, libraries, platform, GPU availability);
- the fact that one split is reused by every model.

## Versioned benchmark protocols (1.13.0)

The `Benchmark` runner compares models on one fixed split. For research
benchmarks that need versioned protocols, per-case evidence and checksummed
artifacts, use the suite layer:

```python
from research_workbench.benchmarking import (
    BenchmarkCase,
    BenchmarkProtocol,
    BenchmarkSuite,
    MetricSpec,
    run_suite,
)
```

See [Benchmarks overview](benchmarks/overview.md) for the lifecycle and
[Result schema](benchmarks/result-schema.md) for the persisted record.
