<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/Scandium-Labs/Skale/main/assets/skale-wordmark-light.png">
    <img
      src="https://raw.githubusercontent.com/Scandium-Labs/Skale/main/assets/skale-wordmark-dark.png"
      alt="SKALE: AI benchmarking and evaluation by Scandium Labs" width="460">
  </picture>
</p>

[![tests](https://github.com/Scandium-Labs/Skale/actions/workflows/tests.yml/badge.svg)](https://github.com/Scandium-Labs/Skale/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/skale.ai.svg)](https://pypi.org/project/skale.ai/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Docs](https://img.shields.io/badge/docs-live-blue.svg)](https://scandium-labs.github.io/Skale/)

SKALE implements machine learning from scratch and leaves the internals visible, so you can inspect how a model trains, why it fails, and what the evidence supports.

> **Not affiliated with SKALE Network** (`skale.network`), the blockchain project.
> This SKALE is an ML benchmarking and evaluation library from Scandium Labs.

> Distribution: `skale.ai` · Import: `skale` · CLI: `skale` (and the historical `rw` alias).
> The `research_workbench` namespace remains available as a 1.x compatibility shim.

**Current release: 1.1.5.** SKALE gives you versioned benchmark protocols, model adapters that declare what they can do, and per-case evidence for every run. The Streamlit dashboard is optional.

You can follow a computation from the arithmetic up. The calculus, the graph, the gradients, the loss curve, the errors and the evidence behind each diagnostic are readable code rather than a framework call.

```
Learn → Implement → Visualise → Experiment → Evaluate & Diagnose → Improve
```

---

## What is implemented

| Subsystem | Status | Highlights |
| --- | --- | --- |
| **Math engine** | stable | Numerical calculus, linear algebra, probability, statistics, test-function optimisation, numerical stability |
| **Data engine** | stable | Synthetic datasets, stratified splits, k-fold, scalers, leakage checks |
| **Classical ML** | stable | Linear/logistic regression, SVM, k-means, PCA, KNN, NB, trees, forests, boosting, calibration wrapper |
| **Neural network engine** | stable | Dense/conv/pool/embedding, attention, transformer encoder/decoder, RNN/GRU/LSTM |
| **Optimisation** | stable | SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, AdamW for both math functions and tensors |
| **Training** | stable | Mini-batch trainer, history, callbacks, early stopping, JSON/NPZ checkpoints, event stream, bounded snapshot recording |
| **Visualisation** | beta | 2-D functions and tangents, decision boundaries, loss curves, 3-D Plotly surfaces, optimiser animations, activation/weight/gradient plots, architecture diagrams |
| **Evaluation** | stable | Typed metrics with input semantics; cross-validation, nested CV, thresholds, calibration |
| **Interpretability & robustness** | beta | Permutation importance, partial dependence, Integrated Gradients, noise/missing-value robustness, distribution shift |
| **RL foundations** | beta | Grid world, value/policy iteration, Q-learning, SARSA |
| **Benchmarking** | beta | Fixed/resampled/k-fold protocols, paired seed comparisons, t and BCa intervals, effect sizes, family-wide Holm correction, timing percentiles |
| **Diagnostics** | beta | 12 evidence-based rules, severity/confidence, limitations, ranked experiment proposals |
| **Experiments** | beta | Manifest schema, split hashes, artifacts, registry, ablation/grid/random search |
| **AI assistant** | experimental | Read-only context, validated structured explanations, offline by default, never executes code |
| **Reporting** | stable | Markdown, HTML, JSON and evidence-based model cards |
| **CLI** | stable | `skale version / doctor / explain / diagnose / demo / benchmark` (`rw` alias) |
| **Research interface** | experimental | Streamlit Lab: Math, Optimisation, Model Studio, Diagnostics, Compare, Assistant |

`stable` means covered by tests and expected to keep its public shape within
1.x. `beta` means usable but still changing. `experimental` means optional and
subject to change without a deprecation cycle.

The test suite checks every tensor operation and loss against central finite differences, verifies the optimiser updates by hand, and covers shape invariants, the benchmark lifecycle, adapter contracts and optional scikit-learn comparisons.

### Scope boundaries

SKALE is a research library, not a certification system or hosted service. It does
not claim that a benchmark score establishes general capability, safety or
alignment. GPU/distributed training, a model hub and domain benchmark packs remain
out of the 1.0 core. See the [documentation index](docs/index.md),
[research workflow](docs/research_workflow.md), [numerical validation](docs/numerical-validation.md)
and [stability policy](docs/stability.md) for implementation details and project scope.

---

## Install

```bash
pip install skale.ai
```

```python
import skale
```

The `research_workbench` import and `rw` command remain available for 1.x code.

For development from source:

```bash
git clone https://github.com/Scandium-Labs/Skale.git
cd Skale
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest
skale version
```

Python 3.11+ is required. Core dependencies are NumPy, SciPy, Pandas and Typer. Matplotlib and Plotly live in the `visualization` extra, Streamlit in `dashboard`, and scikit-learn and PyTorch are optional references used in comparison tests. The core algorithms do not call them.

---

## Quick start

### 1. Mathematics

```python
from skale.math_engine import Calculus

calculus = Calculus()
result = calculus.derivative(lambda x: x**2, point=3)
print(result.value)      # 5.999999999...
print(result)            # DerivativeResult(f'(3)=6, method='central')
```

### 2. Classical machine learning

```python
from skale.data import make_moons, stratified_split
from skale.models import LogisticRegression
from skale.evaluation import accuracy_score, roc_auc_score
from skale.visualization import plot_decision_boundary

data = make_moons(n_samples=400, noise=0.15, seed=7)
train, test = stratified_split(data, seed=7)

model = LogisticRegression(learning_rate=0.5, epochs=500).fit(train.X, train.y)
print("accuracy:", accuracy_score(test.y, model.predict(test.X)))
print(model.equation())

plot_decision_boundary(model, train.X, train.y).savefig("boundary.png")
```

### 3. A neural network with full instrumentation

```python
from skale.data import StandardScaler, make_xor, stratified_split
from skale.evaluation import accuracy_score, roc_auc_score
from skale.math_engine import stable_sigmoid
from skale.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
from skale.training import Trainer, EarlyStopping

data = make_xor(n_samples=500, noise=0.05, seed=1)
train_validation, test = stratified_split(data, test_size=0.2, seed=1)
train, validation = stratified_split(train_validation, test_size=0.25, seed=2)
scaler = StandardScaler().fit(train.X)

model = Sequential([
    Dense(2, 16, seed=1), ReLU(),
    Dense(16, 16, seed=2), ReLU(),
    Dense(16, 1, seed=3),
])
print(model.summary(input_shape=(None, 2)))

trainer = Trainer(
    model,
    optimizer=Adam(model.parameters(), learning_rate=0.01),
    loss=BCEWithLogitsLoss(),
    callbacks=[EarlyStopping(patience=20)],
    seed=1,
)
history = trainer.fit(
    scaler.transform(train.X), train.y.astype(float),
    validation_data=(scaler.transform(validation.X), validation.y.astype(float)),
    epochs=200, batch_size=32,
)
history.plot()

probabilities = stable_sigmoid(model.predict(scaler.transform(test.X)).ravel())
print("test accuracy:", accuracy_score(test.y, (probabilities >= 0.5).astype(int)))
print("test ROC AUC:", roc_auc_score(test.y, probabilities))
```

### 4. Diagnose the training run

```python
from skale.diagnostics import ModelDiagnostics, diagnose

analysis = ModelDiagnostics().analyze(history)
print(analysis.show())

# Or directly from two loss arrays:
report = diagnose([1.0, 0.8, 0.6, 0.45], [1.05, 0.9, 0.85, 1.1])
print(report.report.summary())
```

### 5. Benchmark fairly

```python
from skale.benchmarking import Benchmark
from skale.data import make_blobs
from skale.models import RandomForestClassifier

results = Benchmark(
    dataset=make_blobs(n_samples=300, centers=2, seed=3),
    models=[
        ("rf-50", lambda seed: RandomForestClassifier(n_estimators=50, seed=seed)),
        ("rf-200", lambda seed: RandomForestClassifier(n_estimators=200, seed=seed)),
    ],
    repetitions=5,
    task="classification",
    split_strategy="resample",
).run()

print(results.compare())
results.report("benchmark_report.html")
```

Benchmark limitations: with the default `split_strategy="fixed"`, every repetition
reuses one train/test split, so intervals describe seed variance only.
Deterministic models can produce identical runs; the results are then marked
seed-insensitive and a zero-variance comparison is reported as uninformative.
Use `split_strategy="resample"` or `"kfold"` to include split variation, update
the model factories to accept `seed`, and declare `task=...` explicitly. A
benchmark score never certifies safety, alignment, security or general
capability. See [numerical validation](docs/numerical-validation.md) and
[result interpretation](docs/benchmarks/result-interpretation.md) for the
statistical caveats and evidence record.

### 6. Optional AI assistant (works offline)

```python
from skale.assistant import ResearchAssistant

assistant = ResearchAssistant()          # offline unless a provider is configured
print(assistant.explain_concept("backpropagation"))
print(assistant.explain_experiment(experiment))
```

Set `OPENAI_API_KEY` (OpenAI-compatible) or run Ollama locally to enable an LLM. Without either, the assistant answers from the curated explanation library and recorded evidence only.

---

## CLI

```bash
skale version
skale doctor
skale explain backpropagation
skale diagnose --train "1.0 0.8 0.6 0.45 0.3" --val "1.1 0.9 0.8 0.85 1.0"
skale demo --output outputs/demo --epochs 80
skale benchmark --repetitions 3
```

`skale demo` runs a full workflow in a few seconds: synthetic data, train/validation/test splits, MLP training, evaluation, diagnostics, experiment registry and an HTML report. `rw` remains available as a compatibility alias.

## Interactive Research Lab (optional)

```bash
pip install -e ".[dashboard]"
streamlit run app/Home.py
```

Pages: Math Explorer, Optimisation Lab, Model Studio, Diagnosis Lab, Experiment
Compare and an offline Assistant. The dashboard calls a service facade; it never
recomputes metrics or reaches into tensor internals. Training starts only from an
explicit click, and AI is disabled by default. See `docs/dashboard.md`.

---

## Design principles

Every important computation is a named function or method, not a side effect, and the core algorithms use NumPy alone. scikit-learn and PyTorch appear in the tests as references only. Plots show what the numbers mean instead of printing them.

Seeds, dataset hashes, environment details and code versions are stored with each experiment, so a result can be reproduced rather than assumed. Diagnostics cite the values they measured, and their suggestions are experiments to try, not changes the library applies on its own. The assistant needs a provider; everything else works offline.

---

## Project layout

```
src/research_workbench/
├── math_engine/      calculus, linear algebra, probability, statistics, optimisation
├── data/             datasets, synthetic generators, splits, scaling, validation
├── models/           linear/logistic regression, k-means, PCA
├── neural_networks/  Tensor autograd, layers, activations, losses, initialisers, optimisers
├── training/         trainer, history, callbacks, checkpoints
├── visualization/    2-D, 3-D, animation, architecture and diagnostics plots
├── evaluation/       classification, regression, clustering, calibration
├── benchmarking/     protocol, runner, timing, reports
├── diagnostics/      rules, evidence model, ranked recommendations
├── experiments/      SQLite registry, artifacts, reproducibility
├── assistant/        providers, context builders, offline explanations
├── reporting/        Markdown, HTML, JSON reports
└── cli/              Typer commands

app/                    Optional Streamlit interface (Phase 8 MVP)
├── Home.py
├── pages/              six focused workflows
└── services/           typed facade and view models
```

See [architecture](docs/architecture.md) and the
[module map](docs/architecture/module-map.md).

---

## Verification

```bash
make check                              # tests, lint, types, security, links, smoke
make docs                               # strict documentation build
pytest tests/numerical                  # finite-difference gradient checks
python examples/quickstart.py           # complete Python-only workflow
python examples/neural_network.py       # end-to-end example
python benchmarks/classification/logistic_regression.py --repetitions 20
```

The numerical tests compare every analytic gradient against central finite differences and verify the Adam/SGD update equations by hand.

---

## Honest scope

This is a research and teaching workbench, not a production training framework. The models are deliberately small, the datasets are synthetic or tiny, and benchmark numbers depend on machine load. The diagnostics are heuristics with configurable thresholds, not causal proofs.

Use it to learn how these models work or to test an idea, not to train production models.

---

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for the
development workflow and look for
[good first issues](https://github.com/Scandium-Labs/Skale/labels/good%20first%20issue)
or [help wanted](https://github.com/Scandium-Labs/Skale/labels/help%20wanted)
tasks on the [issue tracker](https://github.com/Scandium-Labs/Skale/issues).
Benchmark, scientific-validation, security and documentation labels mark
focused areas where external contributions are especially useful.

---

## Attribution

Ideas and some implementation patterns are adapted from the author's earlier projects:

- **AI Maths Labs / FROM ZERO** — optimiser equations, strict autograd design, experiment metadata.
- **SK-AutoD** — rule-based training-curve detector thresholds.
- **arams** — provider-agnostic LLM adapter shape.

See [ATTRIBUTION.md](ATTRIBUTION.md) for attribution and [SECURITY.md](SECURITY.md) for the security policy. Code is Apache-2.0 licensed.
