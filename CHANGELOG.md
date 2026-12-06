# Changelog

## Unreleased — Milestone 3 interactive lab MVP

### Added

- Optional Streamlit Research Lab (`app/`) with Home, Math Explorer,
  Optimisation Lab, Model Studio, Diagnosis Lab, Experiment Compare and Assistant.
- Typed facade (`app/services/workbench_facade.py`) so pages never import tensor
  internals or recompute metrics.
- `ui` extra and `docs/dashboard.md`.
- Facade tests and Streamlit AppTest coverage, including a full Model Studio run.

### Fixed

- `visualization.plot_loss_surface` now adapts an `Objective` vector function to
  the scalar `f(x, y)` grid expected by the surface/contour helpers.

### Changed

- Test count increased from 214 to 230.

## Unreleased — Milestone 2 observability

### Added

- `training.events`: ordered, bounded `EventStream` with run/epoch/batch/validation/stop/failure events, subscriber callbacks and JSONL persistence.
- `training.recording`: `RecordingPolicy`, `Snapshot`, and a byte-bounded `SnapshotStore` with checksums and `.npz` export.
- Trainer integration: lifecycle events, optional batch events, weight/gradient/activation snapshots, selected-layer capture and evaluation-mode activation probing.
- `docs/observability.md` and Milestone 2 release evidence.
- Read-only rendering regression tests (parameters and batch-norm statistics).

### Changed

- Trainer now exposes `event_stream`, `recording_policy`, `run_id`, `snapshots` and `snapshot_summary()`.
- Test count increased from 202 to 214.

## Unreleased — Milestone 1 hardening

### Added

- Explicit target/prediction shape policy (`neural_networks.targets`) used by every loss and the trainer. The previous silent `(n,)` × `(n,1)` broadcast into `(n,n)` is no longer possible.
- Property-based tests for sigmoid bounds, softmax distributions, log-sum-exp, shape promotion and broadcast gradient shapes.
- Optional scikit-learn reference comparisons for classification metrics, ROC-AUC with ties, log loss, linear regression coefficients and logistic accuracy.
- `Trainer.status` (`idle`, `running`, `completed`, `stopped`, `failed`) and `Trainer.last_error`.
- `reset_state()` for SGD, AdaGrad, RMSProp and Adam (AdamW inherits).
- `scripts/scan_secrets.py`, `.env.example`, whole-repository lint/format checks in CI.
- Architecture module map and ADRs 001–007.
- Baseline and Milestone 1 release evidence.

### Changed

- Repeated `Tensor.backward()` recomputes intermediate buffers while accumulating on leaf tensors.
- Losses reject incompatible target shapes with `ShapeError`.
- `ruff check .` and `ruff format --check` are now clean across source, tests, examples and scripts.
- Test count increased from 144 to 202.

### Fixed

- Cross-entropy integer-label gradient sign and mean scaling (covered by finite differences).
- Explicit tests for BCE-with-logits and cross-entropy at logits of magnitude 1000.

## 0.1.0 — first working release

### Added

- Mathematical engine: numerical calculus (derivative, gradient, Jacobian, Hessian), linear algebra, probability, statistics, test-function optimisation and numerical stability helpers.
- Data engine: `Dataset`, synthetic generators (blobs, moons, circles, regression, XOR, imbalance), stratified and k-fold splitting, standard/min-max scaling, one-hot encoding, leakage and validation checks.
- Classical models: linear regression (closed form and gradient descent, ridge), binary logistic regression (stable sigmoid, class weights, threshold), k-means (k-means++), PCA (SVD).
- Neural network engine: reverse-mode autograd `Tensor`/`Parameter`, broadcasting-correct gradients, `Module`/`Sequential`, Dense, Dropout, Flatten, BatchNorm1d, LayerNorm, six activations, eight losses, nine initialisers.
- Optimisers: SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, AdamW for both mathematical objectives and tensor parameters.
- Training: mini-batch trainer, history with gradient/parameter norms, callbacks, early stopping with best-weight restoration, NPZ/JSON checkpoints.
- Visualisation: 2-D functions and tangents, loss/metric curves, decision boundaries, regression fits, confusion matrices, Plotly 3-D surfaces, contour paths, optimiser animations, activation/weight/gradient plots, architecture diagrams.
- Evaluation: classification, regression, clustering, calibration and statistical-test helpers.
- Benchmarking: shared-split protocol, repeated seeds, timing and peak memory, Markdown/HTML reports.
- Diagnostics: twelve evidence-based rules, configurable thresholds, severity/confidence, ranked experiment recommendations, custom-rule interface.
- Experiments: SQLite registry, comparison, best-run query, ablation grids, dataset hashing, environment snapshots, checksummed artifacts.
- AI assistant: provider-independent interface, OpenAI-compatible and Ollama adapters (stdlib HTTP), offline explanation library, evidence packages, explicit approval-required proposals.
- Reporting: Markdown, standalone HTML and JSON.
- CLI: `rw version`, `doctor`, `explain`, `diagnose`, `demo`, `benchmark`.
- 144 tests, including finite-difference gradient checks for every tensor operation and loss.

### Known limitations

- Small models and small datasets only.
- Diagnostics are heuristics; thresholds require domain calibration.
- Benchmark reports do not include significance tests.
- No dashboard, CNN/RNN/transformer layers, reinforcement learning, or distributed training yet.
