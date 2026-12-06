# GUIDE — Engineering blueprint

This document is the build guide for the **AI Research and Experimentation Workbench**. It records the product vision, the architecture, the implementation decisions already made, and the work that remains. The README explains *how to use* the library; this file explains *how it is built and extended*.

---

## 1. Product vision

A Python library that lets a researcher move from a mathematical question to a reproducible experiment without losing sight of what happens internally.

The workflow:

1. **Learn** — mathematical definitions, derivations, assumptions.
2. **Implement** — algorithms and components written from scratch.
3. **Visualise** — functions, hyperplanes, activations, gradients, 3-D surfaces, animations.
4. **Experiment** — architecture, hyperparameters, datasets, ablations.
5. **Evaluate and diagnose** — metrics, benchmarks, error analysis, evidence-based findings.
6. **Improve** — ranked experiment proposals, verified by re-running.

The finished system should answer:

- Why does this algorithm work?
- What is happening mathematically?
- Can I see how the parameters change?
- What is happening inside each layer?
- Why is my model failing?
- Which metric should I use?
- How does this model compare with alternatives?
- What experiment should I run next?
- Did the proposed change actually improve the result?

---

## 2. Core principles

| Principle | Consequence in the code |
| --- | --- |
| Transparency over abstraction | Every loss, gradient, update and metric is a visible function; `Trainer` exposes forward → loss → backward → step. |
| From scratch | NumPy only for core algorithms. scikit-learn/PyTorch are optional reference implementations. |
| Visual explanation | Visualisation is a first-class subsystem with stable return values (figures, not side effects). |
| Reproducibility | `Experiment` stores seed, dataset hash, config, environment, code version. |
| Evidence-based diagnostics | `DiagnosticResult` requires `evidence`; recommendations are proposals. |
| Modularity | Subsystems import only what they need; Math/Diagnostics have no ML-framework dependency. |
| Extensibility | Rules, layers, losses, metrics, visualisers and CLI commands have documented interfaces. |
| Optional AI | `ResearchAssistant` works offline; providers are adapters, never dependencies. |

---

## 3. Technology

- Python 3.11+
- NumPy — arrays and the entire from-scratch engine
- SciPy — reference statistics and optional tests
- Pandas — CSV loading
- Matplotlib — static 2-D/3-D and animations
- Plotly — interactive 3-D surfaces
- Pydantic — configuration schema support (available; core config is a dataclass)
- SQLite (stdlib) — experiment registry
- Typer — CLI
- pytest — testing, including finite-difference gradient checks

Optional: scikit-learn (reference comparisons), PyTorch (reference comparisons), Streamlit (future dashboard), Pillow/ffmpeg (animation export).

---

## 4. Architecture

```
              ┌──────────────────────────────┐
              │        Public Python API      │
              │  math / models / nn / eval   │
              └──────────────┬───────────────┘
                             │
  ┌──────────────┬───────────┼────────────┬──────────────┐
  │              │           │            │              │
Math Engine   Data Engine  ML Core   NN Engine     Training
  │              │           │            │              │
  └──────────────┴───────────┴────────────┴──────────────┘
                             │
        ┌────────────────────┼─────────────────────┐
        │                    │                     │
  Visualisation        Evaluation            Benchmarking
        │                    │                     │
        └────────────────────┼─────────────────────┘
                             │
                       Diagnostics
                             │
                     Experiments ── Reporting
                             │
                     AI Assistant (optional)
```

### Dependency direction

- `math_engine` depends on NumPy only (SciPy optional for statistics).
- `data` depends on NumPy (+ Pandas for CSV).
- `models` depends on `data`, `evaluation`, `math_engine`.
- `neural_networks` depends on NumPy only.
- `training` depends on `neural_networks`.
- `visualization` imports Matplotlib/Plotly lazily.
- `evaluation` depends on NumPy.
- `benchmarking` depends on `data`, `evaluation`, `models`.
- `diagnostics` depends on NumPy only.
- `experiments` depends on stdlib + NumPy.
- `assistant` depends on `experiments`/`diagnostics` context shapes and stdlib HTTP (urllib).
- `reporting` depends on `experiments` and report objects.
- `cli` wires everything together.

No forward dependency cycles: diagnostics never imports the trainer; the assistant never imports training or executes code.

---

## 5. Repository map

```
src/research_workbench/
├── config.py                seeds, output dir, environment snapshot
├── exceptions.py            typed error hierarchy
├── math_engine/
│   ├── numerical.py         stability, finite differences, roots, integration
│   ├── calculus.py          Calculus façade, Hessian classification
│   ├── linear_algebra.py    decompositions, norms, projections
│   ├── probability.py       distributions, Bayes, MLE, CLT
│   ├── statistics.py        descriptives, CIs, t-tests, effect size
│   └── optimisation.py      test functions + GD/Momentum/Adam family
├── data/                    Dataset, synthetic, splitting, preprocessing, validation
├── models/                  linear, logistic, k-means, PCA
├── neural_networks/         Tensor/Parameter, modules, layers, losses, initialisers, optimisers
├── training/                Trainer, History, callbacks, checkpoint
├── visualization/           functions, loss curves, boundaries, surfaces, animation, activations, architectures
├── evaluation/              classification, regression, clustering, calibration, statistical tests
├── benchmarking/            runner, protocol, reports
├── diagnostics/             base, rules, recommendations, engine
├── experiments/             experiment, tracker, registry, artifacts, reproducibility
├── assistant/               interface, providers, context, explanations, diagnostics, recommendations
├── reporting/               json, markdown, html, experiment_report
└── cli/                     Typer app
```

---

## 6. Implementation status

### Phase 1 — Foundation ✅

- Installable package (`pyproject.toml`, editable install).
- Numerical utilities with edge-case tests.
- Calculus, linear algebra, probability and statistics.
- 2-D plotting with derivative/tangent support.
- Unit + numerical tests.

### Phase 2 — Classical ML ✅

- Linear regression: closed form, gradient descent, ridge.
- Logistic regression: stable sigmoid, BCE, class weights, threshold.
- K-means with k-means++ and multiple restarts.
- PCA via SVD with variance diagnostics.
- Classification/regression/clustering metrics.
- Decision-boundary and regression-fit plots.

### Phase 3 — Optimisation and 3-D ✅

- SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, AdamW.
- Quadratic/Rosenbrock/saddle/Beale/Rastrigin objectives.
- Interactive Plotly surfaces and contours.
- Matplotlib optimisation animation from recorded paths.

### Phase 4 — Neural network engine ✅

- `Tensor` with reverse-mode autograd, broadcasting-correct gradients.
- `Parameter`, `Module`, `Sequential`.
- Dense, Dropout, Flatten, BatchNorm1d, LayerNorm.
- Sigmoid, Tanh, ReLU, LeakyReLU, ELU, GELU, Softmax.
- MSE, MAE, Huber, BCE, BCE-with-logits, cross-entropy, hinge, KL.
- Xavier/He/LeCun initialisers.
- Architecture summaries and diagrams.
- Finite-difference gradient verification.

### Phase 5 — Training and evaluation ✅

- Mini-batch trainer with gradient clipping and full history.
- Callbacks, early stopping with best-weight restoration.
- NPZ/JSON checkpoints.
- Classification, regression, clustering, calibration metrics.
- Diagnostics engine with 12 rules and ranked recommendations.

### Phase 6 — Experiment management ✅

- SQLite registry, comparison, best-run query.
- Dataset hashing, environment snapshots, reproducibility caveats.
- Ablation grid + runner.
- Markdown/HTML/JSON reports.

### Phase 7 — AI assistant ✅

- `AIProvider` interface; OpenAI-compatible and Ollama adapters (stdlib HTTP).
- Offline explanation library.
- Context builders over model/history/experiment/diagnostics.
- Evidence-grounded prompts with explicit safety rules.
- Proposal-only recommendations.

### Phase 8 — Product interface ✅ MVP

- Optional Streamlit Lab in `app/`, calling a typed facade.
- Math Explorer, Optimisation Lab, Model Studio, Diagnosis Lab, Experiment Compare, Assistant.
- AppTest coverage for all pages and a full Model Studio run.
- Remaining: cancellation, job queue, authentication, architecture editor.

### Later modules ⬜

- CNN/RNN/attention layers.
- Reinforcement learning.
- t-SNE/UMAP adapters.
- Hyperparameter search, Bayesian optimisation.
- Interpretability (permutation importance, integrated gradients, SHAP adapter).
- Robustness/adversarial experiments.
- Statistical significance integrated into benchmark reports.

---

## 7. Mathematical contracts

### Autograd

For every node, operations store a local backward rule. Broadcasting follows:

```
unbroadcast(g, shape): sum leading axes, then sum axes where shape == 1
```

Verified by central finite differences with `h = 1e-6`, tolerance `1e-5`.

### Stable functions

- Sigmoid branches on `x >= 0` so the exponent is never positive.
- Softmax/log-softmax subtract the row maximum.
- BCE-with-logits uses `max(x,0) − x·y + log(1 + exp(−|x|))`.
- Cross-entropy uses log-softmax; integer labels are gathered and negated.

### Optimisers

```
SGD:      θ ← θ − ηg
Momentum: v ← μv + g; θ ← θ − ηv
Adam:     m ← β₁m + (1−β₁)g
          v ← β₂v + (1−β₂)g²
          θ ← θ − η (m/(1−β₁ᵗ)) / (√(v/(1−β₂ᵗ)) + ε)
AdamW:    θ ← θ − ηλθ, then Adam step
```

First-step Adam is verified to equal `−η·sign(g)`.

### Diagnostics thresholds

All thresholds live in `DiagnosticThresholds`. Defaults are heuristics. Findings must include measured evidence; confidence is clipped to `[0, 1]` and describes the *diagnosis*, not model probability.

---

## 8. Public API contracts

```python
from research_workbench.math_engine import Calculus, gradient_descent
from research_workbench.data import Dataset, make_moons, stratified_split, StandardScaler
from research_workbench.models import LinearRegression, LogisticRegression, KMeans, PCA, Sequential
from research_workbench.neural_networks import Dense, ReLU, Adam, MSELoss, Tensor
from research_workbench.training import Trainer, EarlyStopping
from research_workbench.diagnostics import ModelDiagnostics, diagnose
from research_workbench.benchmarking import Benchmark
from research_workbench.experiments import Experiment, ExperimentRegistry
from research_workbench.assistant import ResearchAssistant
from research_workbench.reporting import build_report
```

Key signatures:

```python
Calculus().derivative(function, point) -> DerivativeResult
Trainer(model, optimizer, loss, metrics=None, callbacks=None, grad_clip=None, seed=None)
Trainer.fit(X, y, validation_data=None, epochs=100, batch_size=32) -> History
ModelDiagnostics().analyze(history=None, train_loss=None, val_loss=None, **evidence) -> DiagnosticAnalysis
Benchmark(dataset, models, metrics=None, repetitions=5, seed=42)
Experiment.create(name, config=None, seed=42, **metadata)
```

---

## 9. Testing strategy

| Layer | Tests |
| --- | --- |
| Math | analytical values, numerical integration, roots, eigenvalue classification |
| Data | shapes, split ratios, scaler state, leakage, k-fold coverage |
| Tensor | finite-difference checks for every op; broadcasting; matmul; graph topology |
| Losses | finite-difference checks for BCE, cross-entropy (integer and one-hot), MSE |
| Optimisers | hand-derived first-step equations; clipping |
| Training | XOR convergence, target alignment, callbacks, early stopping, checkpoints |
| Models | parameter recovery, convergence, clustering ARI, PCA reconstruction |
| Evaluation | known-answer metric tests |
| Diagnostics | every rule has a positive and a negative/healthy case |
| Experiments | SQLite round-trip, comparison, hashing, artifacts |
| Benchmarking | protocol invariants, reports |
| Visualisation | headless rendering, axis/data smoke tests |
| Assistant | offline routing, provider fallback, approval semantics |
| Integration | complete workflow to report |

Current result: **322 passed**.

Run:

```bash
pytest
pytest tests/numerical
ruff check src tests
```

---

## 10. Definition of done (first release)

- [x] Correct, tested math engine.
- [x] Multiple from-scratch classical algorithms.
- [x] Autograd, layers, losses, optimisers, trainer.
- [x] Gradient verification.
- [x] 2-D/3-D/animated visualisations.
- [x] Evaluation metrics + calibration.
- [x] Fair benchmark protocol + reports.
- [x] Diagnostics with evidence + ranked experiments.
- [x] Experiment registry + reproducibility metadata.
- [x] Offline-capable assistant with optional providers.
- [x] CLI and documentation.
- [x] Target-shape policy, extreme-logit tests, optimiser state isolation, trainer lifecycle status, property-based tests and optional reference comparisons (Milestone 1).
- [x] Optional dashboard MVP (Phase 8): six workflows, facade boundary, AppTest coverage.

---

## 11. Extending the workbench

### Add a layer

1. Subclass `Module`.
2. Implement `forward(Tensor) -> Tensor` using existing tensor ops.
3. Implement `output_shape(input_shape)` and `get_config()`.
4. Add a finite-difference test in `tests/unit/test_tensor_autograd.py`.
5. Export it from `neural_networks/layers/__init__.py`.

### Add a loss

1. Subclass `_Loss` in `losses.py`.
2. Implement `forward(prediction, target) -> Tensor`.
3. Add a numerical gradient test.
4. Export it from `neural_networks/__init__.py`.

### Add a diagnostic rule

1. Subclass `Rule`.
2. Implement `check(context, thresholds) -> list[DiagnosticResult]`.
3. Every result must include `evidence`, `possible_causes` and `suggested_experiments`.
4. Add the rule to `DEFAULT_RULES` and test both a triggering and a healthy case.

### Add a metric

1. Add a function returning a float.
2. Validate shapes and document edge cases (zero denominator, empty input).
3. Export it from `evaluation/__init__.py`.
4. Add a known-answer test.

### Add an AI provider

1. Subclass `AIProvider`.
2. Implement `generate(messages, context)`.
3. Never execute code, read files or mutate experiments.
4. Return errors as `ProviderError` so the assistant can fall back offline.

---

## 12. Known limitations

- Small-scale only; no GPU, distributed or mixed-precision training.
- Diagnostics are heuristics; thresholds need calibration per domain.
- Benchmark means/stds are descriptive; no significance test is embedded in the report yet.
- Calibration and robustness cover the common cases, not full adversarial evaluation.
- The assistant can summarise but cannot verify a claim beyond the supplied evidence.
- Animation export depends on Pillow/ffmpeg being installed.

---

## 13. Roadmap (next)

1. Streamlit dashboard built strictly on the public API.
2. Convolution and pooling layers with gradient checks.
3. Attention/transformer block with causal-mask tests.
4. Statistical tests embedded in benchmark reports (paired bootstrap, effect size).
5. Hyperparameter search and learning-rate sweeps as first-class experiments.
6. Interpretability: permutation importance, partial dependence, integrated gradients.
7. Robustness: noise/perturbation suites and distribution-shift checks.

The order is intentional: correctness and observability before breadth.
