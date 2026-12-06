# Quickstart — Python only

This is the canonical library workflow. It does not require Streamlit,
Matplotlib, Plotly or network access.

Run it from a checkout:

```bash
python examples/quickstart.py
```

## The workflow

```python
from research_workbench.config import set_seed
from research_workbench.data import StandardScaler, make_moons, stratified_split
from research_workbench.diagnostics import ModelDiagnostics
from research_workbench.evaluation import ClassificationEvaluator
from research_workbench.experiments import (
    Experiment,
    ExperimentRegistry,
    dataset_hash,
    split_manifest,
)
from research_workbench.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
from research_workbench.math_engine import stable_sigmoid
from research_workbench.reporting import build_report
from research_workbench.training import EventStream, RecordingPolicy, Trainer
```

### 1. Data and splits

```python
seed = 42
set_seed(seed)
dataset = make_moons(n_samples=600, noise=0.2, seed=seed)
train_plus_val, test = stratified_split(dataset, test_size=0.2, seed=seed)
train, validation = stratified_split(train_plus_val, test_size=0.25, seed=seed)

scaler = StandardScaler().fit(train.X)          # fitted on train only
train_X = scaler.transform(train.X)
validation_X = scaler.transform(validation.X)
test_X = scaler.transform(test.X)
```

### 2. Model and observable training

```python
model = Sequential([
    Dense(2, 16, seed=seed), ReLU(),
    Dense(16, 16, seed=seed + 1), ReLU(),
    Dense(16, 1, seed=seed + 2),
])

events = EventStream()
trainer = Trainer(
    model,
    optimizer=Adam(model.parameters(), learning_rate=0.01),
    loss=BCEWithLogitsLoss(),
    metrics={"accuracy": lambda y, p: accuracy_score(y.ravel(), (p.ravel() >= 0.5).astype(int))},
    event_stream=events,
    recording_policy=RecordingPolicy(activations="every_epoch"),
    seed=seed,
)
history = trainer.fit(
    train_X, train.y.astype(float),
    validation_data=(validation_X, validation.y.astype(float)),
    epochs=80, batch_size=32,
)
```

### 3. Evaluate once on the test split

```python
probabilities = stable_sigmoid(model.predict(test_X).ravel())
evaluation = ClassificationEvaluator().evaluate(
    test.y,
    probabilities,
    split="test",
    metadata={"model": "mlp", "seed": seed},
)
metrics = {
    "test_accuracy": evaluation["accuracy"],
    "test_roc_auc": evaluation["roc_auc"],
    "val_loss": float(history.val_loss[-1]),
}
```

### 4. Diagnose the recorded evidence

```python
analysis = ModelDiagnostics().analyze(
    history,
    y_true=validation.y,
    y_pred=(model.predict(validation_X).ravel() >= 0.5).astype(int),
    train_X=train_X,
    test_X=validation_X,
)
print(analysis.show())
```

### 5. Preserve the experiment

```python
experiment = Experiment.create(
    name="quickstart_moons_mlp",
    config={"model": "mlp", "layers": [2, 16, 16, 1], "epochs": 80},
    seed=seed,
    dataset_name=dataset.name,
    dataset_hash=dataset_hash(dataset.X, dataset.y),
    model_summary=model.summary(input_shape=(None, 2)),
    metrics=metrics,
    history=history.to_dict(),
    diagnostics=analysis.to_dict(),
    split_manifest=split_manifest(
        {"train": (train_X, train.y), "validation": (validation_X, validation.y), "test": (test_X, test.y)},
        seed,
    ),
)
experiment.record_evaluation(evaluation)
ExperimentRegistry("outputs/quickstart/experiments.sqlite").log(experiment)
build_report(experiment, diagnostics=analysis).save("outputs/quickstart/report.html")
```

## What to inspect

| Object | What it contains |
| --- | --- |
| `trainer.status` | `completed`, `stopped`, or `failed` |
| `events` | ordered run/epoch/validation events |
| `trainer.snapshots` | bounded activation snapshots with checksums |
| `history` | loss, metrics, learning rate, gradient/parameter norms |
| `analysis` | findings with measured evidence, causes and proposed experiments |
| `experiment` | reproducible record of config, seed, data hash and results |

## What it does not prove

The data is synthetic. Metrics do not generalise, diagnostics are heuristics, and
the experiment is not a benchmark. A recommendation is validated only by a new
run measured on the same protocol.
