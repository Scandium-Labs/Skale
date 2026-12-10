# Add a metric

A metric is a callable `metric(y_true, y_pred) -> float`. Higher-is-better
direction is declared where the metric is registered, not inferred from the
name.

## Two ways to use a metric

### 1. In a benchmark

`Benchmark` takes a dictionary of names to callables:

```python
import numpy as np

from research_workbench.benchmarking import Benchmark
from research_workbench.data import make_blobs
from research_workbench.models import LogisticRegression


def balanced_error(y_true, y_pred) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    recalls = [
        float(np.mean(y_pred[y_true == label] == label))
        for label in np.unique(y_true)
    ]
    return 1.0 - float(np.mean(recalls))


data = make_blobs(n_samples=300, n_features=4, centers=3, seed=0)
results = Benchmark(
    data,
    models=[("logistic", LogisticRegression())],
    metrics={"balanced_error": balanced_error},
    repetitions=3,
    seed=0,
).run()
print(results.aggregate()["logistic"]["balanced_error"]["mean"])
```

### 2. As typed evidence

Use `MetricRecord` when you need explicit split, task and direction semantics:

```python
from research_workbench.evaluation import MetricRecord

record = MetricRecord(
    name="balanced_error",
    value=balanced_error(y_true, y_pred),
    split="test",
    task="classification",
    higher_is_better=False,
    n_samples=len(y_true),
    input_kind="label",
    notes="Macro-averaged recall complement.",
)
```

`MetricRecord` rejects unknown splits and records whether the value is finite.

## Rules

- Accept arrays and ravel label/prediction vectors explicitly.
- Reject empty inputs and shape mismatches with a clear error.
- State degenerate-case behaviour (for example, zero positives).
- Keep the direction explicit; do not assume lower is better by name.
- Do not tune on the test split.
- Add a test with a known hand-computed value and a degenerate case.
