# Add a benchmark

A benchmark is a declared protocol, not just a loop over models. Record the
dataset, split, seeds, repetitions, metric definitions, timing boundaries and
limitations.

## Reuse the built-in runner

```python
import numpy as np

from research_workbench.benchmarking import Benchmark
from research_workbench.data import make_moons
from research_workbench.models import LogisticRegression, KNeighborsClassifier


data = make_moons(n_samples=500, noise=0.2, seed=0)
results = Benchmark(
    data,
    models=[
        ("logistic", LogisticRegression(learning_rate=0.3, epochs=300)),
        ("knn", KNeighborsClassifier(n_neighbors=7)),
    ],
    metrics={"accuracy": lambda y, p: float(np.mean(np.asarray(y).ravel() == np.asarray(p).ravel()))},
    repetitions=5,
    test_size=0.2,
    seed=42,
).run()

print(results.aggregate())
print(results.timing_summary())
```

The runner:

- creates one split and reuses it for every model and repetition;
- records the seed for each repetition;
- times fit and predict separately;
- reports mean, standard deviation, min, max and count;
- never presents a single run as the result.

## Declare a custom protocol

For a new benchmark suite, define a small function that returns a structured
result. Prefer plain dictionaries that serialise to JSON.

```python
def run_protocol(dataset, models, repetitions=5, seed=0):
    return {
        "protocol": {
            "dataset": dataset.name,
            "n_samples": int(len(dataset.X)),
            "split": "held-out test",
            "repetitions": repetitions,
            "seed": seed,
            "metrics": {"accuracy": {"direction": "higher", "input": "label"}},
        },
        "limitations": [
            "Synthetic data; results do not generalise.",
            "No hyperparameter search across folds.",
        ],
    }
```

## Rules

- Declare a research question before choosing metrics.
- Keep the test split out of model selection.
- Record exact dataset identifiers or hashes.
- Report uncertainty; do not report a single lucky run.
- Separate timing from metric quality.
- State what was not tested.
- Do not convert a benchmark score into a safety or capability guarantee.

## Model factories

`Benchmark` accepts either a fitted-estimator style object with `fit`/`predict`,
or a factory callable. A factory should accept a `seed` parameter when it has
randomness:

```python
def make_model(seed):
    return MyEstimator(seed=seed)

Benchmark(data, models=[("mine", make_model)], repetitions=3, seed=0)
```

A bare `Sequential` is a differentiable module, not an estimator: it has no
`fit`. Train it with `Trainer`, or wrap it in an estimator that implements
`fit`/`predict` before benchmarking.
