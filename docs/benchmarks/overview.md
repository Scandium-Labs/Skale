# Benchmarks overview

SKALE's benchmark layer turns an evaluation into a versioned, reproducible
record instead of a single number. It is built on top of the existing
`Benchmark` runner and experiment/reporting contracts.

## Install

```bash
python -m pip install skale.ai
```

Core only; no visualization, dashboard, PyTorch, scikit-learn or provider SDK is
required.

## Minimal example

```python
from research_workbench.benchmarking import (
    BenchmarkCase,
    BenchmarkProtocol,
    BenchmarkSuite,
    MetricSpec,
    load_run,
    run_suite,
)
from research_workbench.models import LogisticRegression
from research_workbench.data import make_moons, stratified_split

data = make_moons(n_samples=200, seed=0)
train, test = stratified_split(data, test_size=0.25, seed=0)
model = LogisticRegression(learning_rate=0.3, epochs=300).fit(train.X, train.y)

protocol = BenchmarkProtocol(
    id="moons-label-accuracy",
    version="1.0.0",
    task="binary_classification",
    metrics=(MetricSpec("exact_match", direction="higher", input_kind="label"),),
    repetitions=2,
    seed=0,
    limitations=("Synthetic data; not a capability claim.",),
)
cases = tuple(
    BenchmarkCase(id=f"case-{i:03d}", inputs=test.X[i : i + 1], target=test.y[i : i + 1])
    for i in range(20)
)
suite = BenchmarkSuite(
    id="moons-reliability",
    version="1.0.0",
    description="Per-case label agreement on a synthetic split.",
    task="binary_classification",
    protocol=protocol,
    cases=cases,
    dataset_id="make_moons",
    dataset_version="1.0.0",
    license="synthetic",
)
run = run_suite(suite, model)
directory = run.save("outputs/moons-run")
restored = load_run(directory)
print(restored.to_markdown())
```

Run the complete script:

```bash
python examples/benchmark_suite.py
```

## What a run preserves

- suite id, version and hash;
- protocol id, version and hash;
- model and adapter identity;
- package and environment versions;
- every case result, including failures and exclusions;
- aggregate metric summaries and coverage counts;
- known limitations.

## Model adapters

Use `skale.adapters` when a suite must invoke estimators, generative models,
inspectable networks or remote transports through a common contract. See
[Model adapters](model-adapters.md).

## What it does not claim

A run reports observed behaviour under the recorded protocol. It does not
establish general capability, safety, alignment or security. See
[result interpretation](result-interpretation.md).
