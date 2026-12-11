# SKALE

[![tests](https://github.com/Scandium-Labs/Skale/actions/workflows/tests.yml/badge.svg)](https://github.com/Scandium-Labs/Skale/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/skale.ai.svg)](https://pypi.org/project/skale.ai/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**AI Benchmarking & Evaluation Library by Scandium Labs**

A transparent, from-scratch research environment for **understanding, implementing, benchmarking, evaluating, and diagnosing** machine learning models.

> **Not affiliated with SKALE Network** (`skale.network`), the blockchain project.
> This SKALE is an ML benchmarking and evaluation library from Scandium Labs.

> Distribution: `skale.ai` · Import: `skale` · CLI: `skale` (and the historical `rw` alias).
> The `research_workbench` namespace remains available as a 1.x compatibility shim.

**Current release: 1.0.1** — SKALE benchmarking and evaluation library with versioned benchmark protocols, capability-aware model adapters, per-case evidence, research protocols, attribution, robustness and safe model archives. The dashboard is an optional demonstration client; the library does not require it.

Most libraries make it easy to call `fit()` and hide everything that happened inside. This project does the opposite: the mathematics, the computation graph, the gradients, the loss landscape, the errors, and the evidence for every recommendation are all inspectable.

```
Learn → Implement → Visualise → Experiment → Evaluate & Diagnose → Improve
```

---

## What is implemented

| Subsystem | Status | Highlights |
| --- | --- | --- |
| **Math engine** | ✅ | Numerical calculus, linear algebra, probability, statistics, test-function optimisation, numerical stability |
| **Data engine** | ✅ | Synthetic datasets, stratified splits, k-fold, scalers, leakage checks |
| **Classical ML** | ✅ | Linear/logistic regression, SVM, k-means, PCA, KNN, NB, trees, forests, boosting, calibration wrapper |
| **Neural network engine** | ✅ | Dense/conv/pool/embedding, attention, transformer encoder/decoder, RNN/GRU/LSTM |
| **Optimisation** | ✅ | SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, AdamW for both math functions and tensors |
| **Training** | ✅ | Mini-batch trainer, history, callbacks, early stopping, JSON/NPZ checkpoints, event stream, bounded snapshot recording |
| **Visualisation** | ✅ | 2-D functions and tangents, decision boundaries, loss curves, 3-D Plotly surfaces, optimiser animations, activation/weight/gradient plots, architecture diagrams |
| **Evaluation** | ✅ | Typed metrics with input semantics; cross-validation, nested CV, thresholds, calibration |
| **Interpretability & robustness** | ✅ | Permutation importance, partial dependence, Integrated Gradients, noise/missing-value robustness, distribution shift |
| **RL foundations** | ✅ | Grid world, value/policy iteration, Q-learning, SARSA |
| **Benchmarking** | ✅ | Shared-split protocol, paired seed comparisons, bootstrap CIs, effect sizes, Holm correction, timing percentiles |
| **Diagnostics** | ✅ | 12 evidence-based rules, severity/confidence, limitations, ranked experiment proposals |
| **Experiments** | ✅ | Manifest schema, split hashes, artifacts, registry, ablation/grid/random search |
| **AI assistant** | ✅ | Read-only context, validated structured explanations, offline by default, never executes code |
| **Reporting** | ✅ | Markdown, HTML, JSON and evidence-based model cards |
| **CLI** | ✅ | `rw version / doctor / explain / diagnose / demo / benchmark` |
| **Research interface** | ✅ MVP | Streamlit Lab: Math, Optimisation, Model Studio, Diagnostics, Compare, Assistant |

The test suite includes finite-difference gradient checks for every tensor operation and loss, hand-derived optimiser updates, property-based shape invariants, benchmark lifecycle and adapter contract tests, optional scikit-learn reference comparisons, and explicit target-shape regression tests.

### Scope boundaries

SKALE is a research library, not a certification system or hosted service. It does
not claim that a benchmark score establishes general capability, safety or
alignment. GPU/distributed training, a model hub and domain benchmark packs remain
out of the 1.0 core. See [GUIDE.md](GUIDE.md) for the roadmap.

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

Python 3.11+ is required. Core dependencies are NumPy, SciPy, Pandas and Typer. Matplotlib/Plotly live in the `visualization` extra, Streamlit in the `dashboard` extra, and scikit-learn/PyTorch are optional reference implementations used only in comparison tests — never as substitutes for the from-scratch code.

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
from skale.data import StandardScaler, make_xor, train_test_split
from skale.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
from skale.training import Trainer, EarlyStopping

data = make_xor(n_samples=500, noise=0.05, seed=1)
train, test = train_test_split(data, 0.2, seed=1)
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
    validation_data=(scaler.transform(test.X), test.y.astype(float)),
    epochs=200, batch_size=32,
)
history.plot()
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
from skale.models import LogisticRegression

results = Benchmark(
    dataset=make_blobs(n_samples=300, centers=2, seed=3),
    models=[
        ("lr-0.5", lambda: LogisticRegression(learning_rate=0.5, epochs=300)),
        ("lr-0.05", lambda: LogisticRegression(learning_rate=0.05, epochs=300)),
    ],
    repetitions=3,
).run()

print(results.compare())
results.report("benchmark_report.html")
```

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
rw version
rw doctor
rw explain backpropagation
rw diagnose --train "1.0 0.8 0.6 0.45 0.3" --val "1.1 0.9 0.8 0.85 1.0"
rw demo --output outputs/demo --epochs 80
rw benchmark --repetitions 3
```

`rw demo` runs the complete workflow — synthetic data, train/validation/test splits, MLP training, evaluation, diagnostics, experiment registry, and an HTML report — in a few seconds.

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

1. **Transparency over abstraction.** Every important computation is a named function or method, not a side effect.
2. **From scratch.** Core algorithms use NumPy only. scikit-learn and PyTorch are references, not backends.
3. **Visual explanations.** Mathematics and training dynamics are plotted, not just printed.
4. **Reproducibility is recorded, not assumed.** Seeds, dataset hashes, environments and code versions are stored with each experiment.
5. **Evidence before advice.** Diagnostics cite measured values. Recommendations are experiment proposals, never automatic changes.
6. **AI is optional.** The library is fully functional offline and never requires a provider.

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

See [docs/architecture.md](docs/architecture.md) and [GUIDE.md](GUIDE.md).

---

## Verification

```bash
pytest                                   # full test suite
pytest tests/numerical                   # finite-difference gradient checks
ruff check src tests                     # lint
ruff format --check src tests            # formatting
python scripts/verify_installation.py     # dependency + smoke check
python examples/quickstart.py            # complete Python-only workflow
python examples/neural_network.py        # end-to-end example
```

The numerical tests compare every analytic gradient against central finite differences and verify the Adam/SGD update equations by hand.

---

## Honest scope

This is a research and teaching workbench, not a production training framework. The models are deliberately small, the datasets are synthetic or tiny, and benchmark numbers depend on machine load. The diagnostics are heuristics with configurable thresholds, not causal proofs.

The goal is not to replace PyTorch or scikit-learn. It is to make a meaningful subset of machine learning completely observable.

---

## Attribution

Ideas and some implementation patterns are adapted from the author's earlier projects:

- **AI Maths Labs / FROM ZERO** — optimiser equations, strict autograd design, experiment metadata.
- **SK-AutoD** — rule-based training-curve detector thresholds.
- **arams** — provider-agnostic LLM adapter shape.

See [ATTRIBUTION.md](ATTRIBUTION.md) for attribution and [SECURITY.md](SECURITY.md) for the security policy. Code is Apache-2.0 licensed.
