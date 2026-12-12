# Benchmarking

A benchmark is only useful if the protocol is controlled. The engine enforces the parts that are easy to get wrong.

## Protocol guarantees

1. **Controlled splitting.** Every model sees the same split within a repetition. The split is fixed by default and can be resampled or k-fold.
2. **Recorded seeds.** Each repetition uses `base_seed + repetition`; the seed is stored.
3. **Separate timing.** Training and inference are timed independently.
4. **Warm-up excluded.** Warm-up runs are performed but not reported.
5. **Mean ± standard deviation.** Never a single lucky run.
6. **No test-set selection.** Test data is only used for the final measurement.

## Usage

```python
from skale.benchmarking import Benchmark
from skale.data import make_blobs
from skale.models import LogisticRegression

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
from skale.evaluation import f1_score, roc_auc_score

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
4. Report effect size alongside p-values.
5. Never tune on the test set.

The workbench provides `paired_t_test`, `welch_t_test`, `bootstrap_ci` and `cohens_d` in `skale.evaluation`.

## Statistical comparison

Aggregates are descriptive. For paired comparisons, use seeds as pairs and report
an interval and effect size alongside the p-value.

```python
comparison = results.statistical_compare(
    baseline_model="logistic-fast",
    metrics=["accuracy"],
    alpha=0.05,
    correction="holm",
    family="all",
    variance_correction="auto",
)
print(comparison["accuracy"].summary())

results.report("benchmark.html", baseline_model="logistic-fast")
```

What is computed for each candidate:

- mean paired difference (candidate − baseline);
- a paired t interval below 30 pairs, and a BCa bootstrap interval otherwise;
- paired t-test p-value;
- paired effect size `d_z = mean(difference) / std(difference)`;
- Nadeau–Bengio corrected variance when the benchmark resamples or uses k-fold
  splits (enabled automatically by `variance_correction="auto"`);
- Holm–Bonferroni adjusted p-value across the full metric × candidate family by
  default (`family="all"`), or within each metric (`family="metric"`).

Requirements and limits:

- models must share the same seed schedule; comparisons are matched by seed;
- seeds must be unique within a model; duplicate seeds are rejected;
- at least two paired runs are required; intervals below 10 pairs are flagged;
- small repetition counts give wide intervals and unstable p-values;
- with a fixed split, intervals describe seed variance only, not test-set
  sampling variance; use `split_strategy="resample"` or `"kfold"` to include
  split variation;
- zero-variance comparisons are marked uninformative rather than reported as
  definitive;
- statistical significance is **not** practical importance;
- test data must not be reused for model selection.

## Splitting strategies

`Benchmark` accepts `split_strategy="fixed"`, `"resample"` or `"kfold"` and an
explicit `task="classification" | "regression"`.

| Strategy | Behaviour | What the interval describes |
| --- | --- | --- |
| `fixed` (default) | One split reused for every repetition | Model-seed variance only |
| `resample` | A new train/test split for each repetition | Seed and split-sampling variance |
| `kfold` | Repeated k-fold evaluation, reshuffled after each cycle | Fold-to-fold and seed variance |

Every model sees the same split for a given repetition or fold, so paired seed
comparisons remain valid. `resample` and `kfold` enable the Nadeau–Bengio
variance correction automatically.

```python
benchmark = Benchmark(
    dataset=dataset,
    models=models,
    repetitions=10,
    split_strategy="resample",
    task="classification",
    on_metric_error="raise",
)
```

All models see the same split for a given repetition, so seed pairing remains
valid. `on_metric_error="raise"` is the default; use `"nan"` only when a metric
is allowed to fail for some models, and note that the failed value is excluded
from comparisons.

## Timing distributions

`results.timing_summary()` reports mean, median and p95 for fitting and inference,
plus mean peak memory where measured. The text report shows median and p95 rather
than a single wall-clock number. Timing remains sensitive to machine load.

Memory is measured in a separate, untimed pass, so `measure_memory=True` (the
default) does not inflate the reported fit time. Disable it when memory numbers
are not needed and a second fit would be expensive.

## Protocol metadata

Every result stores:

- train/test dataset hashes;
- split sizes and test fraction;
- seed, repetitions and warm-up policy;
- metric callable names;
- environment snapshot (Python, libraries, platform, GPU availability);
- the task, split strategy, number of folds and whether the split was reused
  across repetitions;
- per-run train and test sizes.

## Versioned benchmark protocols

The `Benchmark` runner compares models on a shared split for each repetition:
fixed by default, optionally resampled or k-fold. For research benchmarks that
need versioned protocols, per-case evidence and checksummed artifacts, use the
suite layer:

```python
from skale.benchmarking import (
    BenchmarkCase,
    BenchmarkProtocol,
    BenchmarkSuite,
    MetricSpec,
    run_suite,
)
```

See [Benchmarks overview](benchmarks/overview.md) for the lifecycle and
[Result schema](benchmarks/result-schema.md) for the persisted record.
