# Getting started

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Verify:

```bash
rw doctor
python scripts/verify_installation.py
```

## First mathematical result

```python
from research_workbench.math_engine import Calculus, gradient_descent

calculus = Calculus()
print(calculus.derivative(lambda x: x**3, point=2).value)   # ~12

result = gradient_descent("rosenbrock", learning_rate=0.01, iterations=500, method="adam")
print(result.final_loss, result.final_point)
```

## First model

```python
from research_workbench.data import make_blobs, stratified_split
from research_workbench.models import LogisticRegression
from research_workbench.evaluation import accuracy_score

data = make_blobs(n_samples=300, centers=2, cluster_std=0.8, seed=2)
train, test = stratified_split(data, seed=2)

model = LogisticRegression(learning_rate=0.5, epochs=400).fit(train.X, train.y)
print(accuracy_score(test.y, model.predict(test.X)))
print(model.equation())
```

## First neural network

```python
from research_workbench.data import make_moons, stratified_split, StandardScaler
from research_workbench.neural_networks import Sequential, Dense, ReLU, Adam, BCEWithLogitsLoss
from research_workbench.training import Trainer

data = make_moons(n_samples=400, noise=0.2, seed=3)
train, test = stratified_split(data, seed=3)
scaler = StandardScaler().fit(train.X)

model = Sequential([Dense(2, 16, seed=1), ReLU(), Dense(16, 1, seed=2)])
trainer = Trainer(model, Adam(model.parameters(), 0.01), BCEWithLogitsLoss(), seed=3)
history = trainer.fit(
    scaler.transform(train.X), train.y.astype(float),
    validation_data=(scaler.transform(test.X), test.y.astype(float)),
    epochs=100, batch_size=32,
)
print(model.summary(input_shape=(None, 2)))
history.plot()
```

## First diagnosis

```python
from research_workbench.diagnostics import ModelDiagnostics

analysis = ModelDiagnostics().analyze(history)
print(analysis.show())
```

Or from raw curves:

```python
from research_workbench.diagnostics import diagnose

analysis = diagnose(
    train_loss=[1.0, 0.8, 0.6, 0.45, 0.3, 0.2],
    val_loss=[1.05, 0.9, 0.8, 0.85, 1.0, 1.2],
)
print(analysis.report.summary())
```

## Run the complete demo

```bash
rw demo --output outputs/demo
```

This writes an experiment registry, an HTML report and prints the diagnostics. No network access is required.
