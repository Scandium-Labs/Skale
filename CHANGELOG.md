# Changelog

## 1.1.5 — 2026-12-18

### Added

- Gitleaks configuration and a pinned CI secret-scan job alongside the offline
  heuristic scanner.
- Release artifact verification against PyPI digests and attestation endpoints.
- Neural-network, robustness and interpretability reference benchmark scripts.

### Changed

- Release process documents gitleaks, artifact verification and checksum
  pinning for downloaded model archives.
- Added `.mailmap`, contributor issue-label guidance and a README contributing
  section linking good-first and help-wanted issues.

## 1.1.4 — 2026-12-18

### Fixed

- `average_precision_score` now uses one operating point per distinct score
  threshold, so tied scores are order-independent and match scikit-learn.
- Classification, regression and calibration metrics reject NaN/infinity and
  probabilities outside `[0, 1]`; undefined ratios emit
  `UndefinedMetricWarning` and accept `zero_division=0|1`.
- `roc_auc_score` now uses average ranks and linear memory instead of a
  quadratic positive-by-negative matrix.
- Paired benchmark statistics raise on non-finite metric values by default,
  accept `nan_policy="omit"` with `n_dropped` reporting, and mark zero-variance
  comparisons degenerate with undefined p-values and effect sizes.
- Model and checkpoint archives enforce a `max_elements` parameter budget,
  reject malformed JSON/configurations as `ModelArchiveError`, reject
  non-finite JSON constants, and checksum manifest, architecture and arrays.
  `load_model` and `load_checkpoint` accept `expected_sha256` for out-of-band
  digest pinning.
- Checkpoint optimizer restore accepts only declared optimizer `STATE_KEYS`,
  validates scalar/array types and finiteness, and requires floating optimizer
  arrays.
- Archive and checkpoint writes are atomic; failed serialisation no longer
  truncates an existing file.
- Assistant providers refuse redirects so API keys are never forwarded to
  another origin; Ollama availability probing is lazy rather than performed in
  the constructor.
- `RemoteAdapter` enforces transport timeout support, redacts endpoint
  credentials and query strings from provenance, does not retry auth failures,
  and uses exponential backoff with jitter for transient failures.
- Replaced runtime `assert` checks in source modules with explicit errors.
- Adapter descriptor and model-summary failures are recorded in evidence rather
  than silently dropped; environment git metadata uses the package checkout
  rather than the caller's working directory.
- Expanded the heuristic secret scanner patterns and added explicit read-only
  workflow permissions and PyPI attestation settings.

### Changed

- Serialization and security documentation describe nested budgets,
  `max_elements`, checksum scope, `expected_sha256` and optimizer allow-lists.
- Result interpretation documentation covers non-finite pairs, degenerate
  comparisons, small-pair warnings and paired-sample assumptions.

## 1.1.3 — 2026-12-12

### Added

- A reproducible reference benchmark collection covering classification,
  regression, clustering, optimizer convergence and statistical validation.
- A numerical-validation page and reference tests for normalisation layers,
  hand-calculated optimizer updates and metric definitions.
- Benchmark smoke tests that execute every committed reference script.

### Fixed

- Silhouette score now excludes the sample itself from its own-cluster mean
  distance, matching the standard definition and scikit-learn.

## 1.1.2 — 2026-12-12

### Added

- Example execution tests that run the quickstart and neural-network scripts,
  plus guards against validation/test-set leakage.
- A relative-link checker and release-version consistency checker, wired into
  `make check` and CI.
- Python 3.14 in the full test matrix and classifiers, plus a non-blocking
  Python 3.15 preview job.
- An optional-dependency audit job for the visualization and dashboard extras.
- `CITATION.cff` and a scientific-validation issue template.
- A reproducible reference benchmark comparing SKALE and scikit-learn logistic
  regression, with protocol metadata and statistical comparisons.
- `make docs` and `make check-all` targets.

### Changed

- Examples and installation verification now use the canonical `skale`
  namespace; the `research_workbench` compatibility path is still tested.
- Documentation now matches runtime behavior for metric failures, security
  support, platform coverage and benchmark split strategies.
- README CLI examples use `skale` first, with `rw` documented as an alias.
- Pre-rename 1.10–1.13 history is explicitly separated from `skale.ai` releases.

### Fixed

- The neural-network example and README quickstart now use separate training,
  validation and test partitions; preprocessing is fitted on training data only
  and the test set is used once for final evaluation.
- Removed the broken `GUIDE.md` references from the README.

## 1.1.1 — 2026-12-12

### Added

- `mypy` and `bandit` checks in CI and the release workflow.
- A minimum dependency-versions CI job covering NumPy 1.24, SciPy 1.10,
  pandas 2.0 and Typer 0.15.
- An honest maturity table in the README.

### Changed

- Merged the development setup page into the development guide; the old URL
  redirects to the merged page.
- Raised the Typer minimum to 0.15 to avoid an incompatible Click resolution.
- Removed the stale 1.10.0 performance results page from the docs navigation and
  marked it as a historical artifact.

### Fixed

- Typed the public package end to end; `mypy src` is clean.
- Added a NumPy < 2 fallback for `trapezoid` integration.

## 1.1.0 — 2026-12-12

### Fixed

- Benchmark timing no longer runs under `tracemalloc`; memory is measured in a
  separate untimed pass. `measure_memory=True` no longer inflates fit times.
- Paired comparisons use t intervals below 30 pairs, warn below 10 pairs, report
  zero-variance comparisons as uninformative, reject duplicate seeds and list
  skipped candidates in the notes.
- Benchmark runs warn when a model factory ignores the seed, and fixed-split
  results record whether a model produced identical predictions across
  repetitions (`seed_sensitive`).
- Resampled and k-fold benchmarks apply the Nadeau-Bengio corrected variance.
  Holm correction now defaults to the full metric x candidate family.
- Inner `.npz` arrays are validated against the manifest and a decompression
  budget before NumPy loads them, closing the nested archive bomb in model and
  checkpoint loading.
- Metric failures raise by default; `on_metric_error="nan"` keeps the old
  behaviour with a warning.
- JSON reports map non-finite values to `null` and use `allow_nan=False`.
- Assistant providers validate base URLs (HTTPS or loopback HTTP), parse
  `RW_TEMPERATURE` safely, cap response size and retry only transport, 429 and
  5xx failures. `RemoteAdapter` no longer retries programming errors.
- The secret scan falls back to a filesystem walk outside git checkouts.

### Added

- `Benchmark(task=..., split_strategy="fixed" | "resample" | "kfold")`,
  `on_metric_error`, and per-run train/test sizes.
- `py.typed` markers and package data for `skale` and `research_workbench`.
- Statistical regression tests for interval coverage and family-wise error.

### Changed

- Development status classifier is now Beta.
- `.gitignore` covers mypy, Hypothesis and serialized model artifacts.
- GitHub Actions are pinned by commit SHA, with Dependabot configured for the
  action and pip ecosystems.

## 1.0.3 — 2026-12-12

### Added

- Generated API reference built with mkdocstrings (`docs/reference.md`), covering
  benchmarking, adapters, evaluation, diagnostics and serialization.
- Docs deployment workflow (`docs.yml`) publishing to GitHub Pages at
  https://scandium-labs.github.io/Skale/ on every push to `main`.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, issue forms and a pull request
  template.
- `mkdocstrings[python]` in the `docs` extra.

### Changed

- README opens with the SKALE wordmark. It ships as a transparent PNG in two
  polarities so it stays legible on light and dark backgrounds; PyPI's renderer
  drops the `<source>` element and uses the dark variant.
- README status tables use plain words instead of check marks, and the docs
  navigation lists user-facing pages instead of every internal release-evidence
  file.
- Architecture decision records (ADR 001–010) and the module map are now in the
  docs navigation.

## 1.0.2 — 2026-12-11

### Added

- `tests/public_api/test_release_metadata.py` pins the licence, version and
  project URLs so the package metadata, the `LICENSE` file and the README can
  no longer drift apart silently.
- README CI badge linked to the actual workflow runs, and a disclaimer that
  SKALE is not affiliated with SKALE Network (`skale.network`).
- `SECURITY.md` now has an explicit supported-versions table, a private
  reporting link and a response expectation.

### Changed

- README and documentation prose rewritten to remove AI writing patterns:
  "not just X, but Y" contrasts, slogan-style principles, one-line closers,
  em-dash connectors and bold labels that carried no information. No code,
  command, path, link or technical claim changed.

- PyPI project URLs now point at the product site and the rendered docs instead
  of the GitHub README anchor, and add Changelog, Bug Tracker and Security.
  `docs_url` and `bugtrack_url` were previously empty on PyPI.
- Added author and maintainer contact emails so the metadata is not anonymous.

## 1.0.1 — Relicensed to Apache-2.0

### Changed

- The project is now released under the Apache License 2.0. `LICENSE` contains
  the full Apache-2.0 text, and the `pyproject.toml` metadata now declares
  `license = "Apache-2.0"` with the `Apache Software License` classifier.
- `ATTRIBUTION.md` now states the repository's own licence explicitly and
  distinguishes it from the licences of the source projects the patterns were
  adapted from.
- No public API, behaviour or dependency changed in this release. It exists so
  the published distribution metadata matches the repository.

## 1.0.0 (skale.ai) — First SKALE Release: Namespace and Model Adapters

### Added

- Primary `skale` import namespace. `research_workbench` remains a compatibility
  shim exposing the same modules and objects.
- `skale` CLI entry point; the `rw` command remains available.
- Capability-aware model adapters in `skale.adapters`:
  - `PredictionAdapter`, `NativePredictionAdapter`, `SklearnPredictionAdapter`;
  - `GenerativeAdapter`, `LocalGenerativeAdapter`;
  - `SequentialInspectionAdapter` for activations, input gradients and layer
    metadata with state restoration;
  - `RemoteAdapter` with explicit network opt-in, retries, response validation and
    secret redaction.
- `Capability`, `ModelDescriptor` and capability declarations.
- `BenchmarkProtocol.required_capabilities`; `run_suite` rejects incompatible
  adapters before executing cases.
- Adapter provenance in benchmark run records and reports.
- `examples/model_adapters.py` and adapter contract tests.

### Changed

- First release under the `skale.ai` distribution, consolidating the 1.x
  `ai-research-workbench` work into the primary `skale` namespace.
- CLI version output now reports `skale.ai`.
- Installation, quickstart, stability and compatibility docs use `skale`.

### Compatibility

- `import research_workbench` and `rw` continue to work.
- No experiment, event, snapshot, `.rwmodel` or `.rwcheckpoint` schema changed.
- Optional adapters add no core dependency.

### Scope

- No PyTorch, Hugging Face or provider SDK is bundled; adapters accept compatible
  objects or injected transports.
- Remote execution requires `allow_network=True`.
- Checksums and adapter identities are not signatures or provider attestations.

---

The entries below (`1.13.0` through `0.1.0`) are the pre-rename
`research_workbench` lineage. They predate the `skale.ai` distribution and are
not PyPI releases of SKALE.

## 1.13.0 — Benchmark Protocols and Suite Registry

### Added

- `BenchmarkProtocol` with versioned metrics, seeds, repetitions, split and
  limitations, plus a deterministic protocol hash.
- `BenchmarkCase` and `BenchmarkSuite` with stable case ids, exclusions, dataset
  provenance and a deterministic suite hash.
- `run_suite` lifecycle with validation, per-case execution, error capture,
  exclusions, repetitions and aggregate metrics.
- `SuiteRun` with JSON serialization, Markdown evidence reports, checksummed
  `save()` artifacts and verified `load_run()`.
- `MetricSpec` declarations for direction and input kind.
- Executable example `examples/benchmark_suite.py` and 15 lifecycle tests.

### Changed

- `research_workbench.benchmarking` exports the protocol layer alongside the
  existing `Benchmark` runner.
- Benchmarking documentation now covers protocols, suite authoring, result
  schemas, reproducibility and interpretation.

### Scope

- Existing `Benchmark`, statistics and report APIs are unchanged.
- Model adapters and benchmark packs remain future work (1.14.0 / 1.15.0).
- 1.13.0 records descriptive aggregates only; no confidence intervals or
  between-repetition variance decomposition.
- `timeout_seconds` is metadata, not enforced execution control.

## 1.12.0 — Developer Experience and Release Engineering

### Added

- External-install verifier that builds a wheel, creates a clean virtual
  environment, installs only the wheel and runs the canonical workflow.
- Extension-author guides for estimators, layers, optimisers, metrics,
  diagnostics, benchmarks, visualisers and assistant providers.
- Contributing, development-setup, release-process and release-evidence docs.
- Executable integration tests for the documented extension contracts.
- CI jobs for core-only install, optional-extras matrix, wheel build, metadata
  validation and external installation.
- Tag-only release workflow with version/tag verification and trusted publishing.

### Changed

- Installation docs use the real distribution name `ai-research-workbench`.
- Stability and compatibility policies state the 1.x deprecation and migration
  rules explicitly.
- Documentation navigation covers performance, serialization, extending and
  release engineering.

### Scope

- No public API rename; distribution, import namespace and `rw` are unchanged.
- Optional extras remain independent of the core install.
- The release workflow publishes only from an approved tag and environment.

## 1.11.0 — Safe Model Archives and Checkpoints

### Added

- `research_workbench.serialization` with `save_model` / `load_model` for
  versioned, data-only `.rwmodel` inference archives.
- `save_checkpoint` / `load_checkpoint` for versioned `.rwcheckpoint` training
  checkpoints with optimizer state.
- `ModelArchiveError` for documented serialization failures.
- Archive format, security and compatibility documentation.
- Tests for round trips, fresh-process loading, checksums, schema versions,
  traversal, duplicate entries, size limits, dtype/shape mismatches and
  unsupported model families.

### Security

- Arrays load with `allow_pickle=False`; object arrays are rejected.
- Layer operations are whitelisted; no class paths or code are stored.
- Entry names, sizes, checksums, parameter names, shapes and dtypes are validated
  before the model is returned.

### Scope

- Only `Sequential` models built from the documented operation subset are
  supported.
- Checkpoints do not store architecture.
- Checksums detect corruption; they are not signatures.

## 1.10.0 — Profiling and Targeted Performance

### Added

- Repeatable benchmark runner covering K-means, Dense, Conv2D, decision trees,
  attention and GRU workloads.
- `cProfile` training script and `tracemalloc` memory script.
- Benchmark methodology, profiling workflow and measured-results documentation.
- Numerical equivalence test comparing optimised and reference tree split search.

### Changed

- `DecisionTreeClassifier` split search uses cumulative class counts, reducing
  impurity evaluation from `O(n²·k)` to `O(n·k)` per feature.
- Performance notes now point to the recorded 1.10.0 methodology and results.

### Scope

- Timings are machine-dependent smoke measurements, not leaderboard claims.
- Conv2D, attention and recurrent layers remain readable Python implementations.
- No new runtime dependency, backend or public API rename.

## 1.9.0 — Research Protocols and Evaluation Integrity

### Added

- `GroupKFold`, `GroupShuffleSplit` and `TimeSeriesSplit`.
- Nested cross-validation (`nested_cross_validate`) with inner selection and outer
  estimation separated.
- `ThresholdSelector`/`ThresholdSelection` fitted on validation data only.
- `CalibratedClassifier` with out-of-fold sigmoid (Platt) calibration.
- Metric records now record input kind (label/probability/continuous), averaging,
  positive label and threshold.
- Protocol tests for group leakage, chronology, nested CV, threshold constraints,
  calibration and metric semantics.

### Changed

- Test count increased from 390 to 400.

### Scope

- Group/time splitting does not solve all leakage forms.
- Nested CV is in-process K-fold, not distributed.
- Only sigmoid calibration is implemented; isotonic/SHAP remain deferred.
## 1.8.0 — Integrated Gradients

### Added

- `integrated_gradients` for differentiable workbench models, with configurable
  baseline, target output and integration steps.
- `IntegratedGradientsResult` with attributions, completeness error, summary and
  JSON-compatible serialisation.
- Tests for exact linear attribution, determinism, multiclass target selection,
  state/gradient preservation and invalid inputs.
- Interpretability documentation.

### Changed

- Test count increased from 384 to 390.

### Notes

Integrated Gradients is an attribution method relative to a chosen baseline; it is
not a causal explanation. SHAP remains an optional future adapter.
## 1.7.0 — Scientific Reliability

### Added

- Numerical correctness matrix mapping public components to tests.
- Property tests for broadcast gradients, batched matmul, reductions,
  `stack`/`getitem` and `no_grad`.
- Stability suite for extreme softmax/log-sum-exp, ill-conditioned matrices,
  zero-variance columns, constant targets, single-class evaluation, fully masked
  attention and long recurrent sequences.
- Reproducibility tests for seeds, generators, initialisation, splits, split
  manifests, train-only scaling, benchmarks and k-means.
- Stable-signature contract tests for major public APIs.

### Fixed

- `Pipeline` now fits feature transformers on training arrays and transforms
  datasets without refitting statistics; previously it passed `Dataset` objects
  to scalers that expect arrays.
- Fully masked attention queries now raise a clear `ValueError` instead of
  silently producing NaNs.

### Changed

- Test count increased from 357 to 384.
## 1.6.0 — Model Cards and Split Comparison

### Added

- `render_model_card` / `save_model_card` generating Markdown from recorded
  experiment evidence, metrics, diagnostics, artifacts and limitations.
- `compare_split_manifests` for detecting incompatible dataset splits.
- Tests for model cards and split comparison.
- Model-card documentation and updated reporting API inventory.

### Changed

- Test count increased from 353 to 357.

### Notes

Model cards are generated from recorded evidence only. They do not compute new
metrics, claim causality, or replace a reproducibility audit.
## 1.5.0 — Recurrent Layers, Decoders, Search and Robustness

### Added

- Vanilla `RNNCell`/`RNN`, `GRUCell` and `LSTMCell` sequence wrappers.
- Cross-attention support in `MultiHeadAttention`.
- `TransformerDecoderBlock` and `TransformerDecoder`.
- `grid_search` and `random_search` with cross-validated `SearchResult`.
- `missing_value_robustness` and `distribution_shift_evaluation`.
- Recurrent/search examples and documentation.
- Tests for recurrent gradients, decoder masking/memory dependence, search and
  extended robustness.

### Changed

- Test count increased from 338 to 353.

### Deferred

- Variable-length sequence packing and truncated BPTT.
- Large-scale transformer training and tokenisers.
- Bayesian/evolutionary hyperparameter search.
- Adversarial attacks and formal threat models.
## 1.4.0 — Research Workflow, Interpretability, Robustness and RL Foundations

### Added

- `cross_validate` and `CrossValidationResult` with per-fold metrics.
- `permutation_importance` and `partial_dependence`.
- `noise_robustness` with clean/perturbed performance and relative drop.
- Tabular RL: `GridWorld`, value iteration, policy iteration, Q-learning and
  SARSA.
- `examples/research_workflow.py` and `examples/rl_gridworld.py`.
- Research-workflow and RL guides.

### Changed

- Test count increased from 329 to 338.

### Scope

- Robustness covers additive Gaussian noise only.
- Interpretability is model-agnostic, not causal.
- RL is tabular and deterministic; no deep RL or continuous actions.
## 1.3.0 — Neural Building Blocks

### Added

- `PositionalEncoding` with fixed sinusoidal encoding.
- `PositionwiseFeedForward` with ReLU/GELU and optional dropout.
- `TransformerEncoderBlock` with pre-norm residual attention and feed-forward.
- `TransformerEncoder` stack.
- Causal-mask, shape, parameter-count and finite-gradient tests.
- `examples/transformer_blocks.py` and a transformer-blocks guide.

### Changed

- Test count increased from 322 to 329.

### Deferred

- Vanilla RNN, GRU and LSTM in staged releases.
- Decoder blocks and cross-attention.
- Tokenisers, language-model training and pretrained weights.
## 1.2.0 — Classical Completion

### Added

- `LinearSVC`: binary linear hinge-loss SVM with L2 regularisation, decision
  scores, loss history and explicit linear-only scope.
- `DecisionTreeRegressor`: CART regression tree with squared-error reduction.
- `GradientBoostingRegressor`: sequential residual fitting with shrinkage,
  subsampling, staged predictions and feature importances.
- Optional scikit-learn reference checks for linear-SVM accuracy and
  gradient-boosting error range.
- `examples/classical_completion.py` and a classical-completion guide.

### Changed

- Test count increased from 312 to 322.

### Scope

- No kernel SVM, multiclass SVC, SVR, boosting classification, early stopping or
  quantile/Huber losses in this release.
## 1.1.0 — Read-Only Assistant Context API

### Added

- `ExperimentContext`, `AssistantContextBuilder` and `build_experiment_context`
  for bounded, redacted, deterministic evidence packages.
- Context provenance, evidence references and explicit truncation/omission flags.
- `AssistantExplanation`, `AssistantObservation` and `validate_explanation` for
  structured assistant output.
- `AssistantResponseError`; malformed provider JSON/schema is rejected rather
  than silently repaired.
- `ResearchAssistant.build_context`, `explain_experiment_structured` and
  `explain_diagnostic`.
- Security/privacy documentation and an executable context example.
- Tests for redaction, size limits, deterministic context, provider validation,
  offline/no-network behaviour and proposal safety.

### Changed

- Test count increased from 297 to 312.
- Provider failures remain `ProviderError`; invalid responses are distinguishable.

### Notes

The core package still makes no network calls and requires no AI dependency. The
assistant remains optional; provider adapters are experimental.
## 1.0.0 — Stable Python Library

### Stability

- Public core APIs, result schemas, event/snapshot model and documented extension
  interfaces are declared stable.
- `docs/stability.md` defines stable/experimental/internal tiers, the support
  matrix and the versioning policy.
- A public stability test asserts that the documented stable inventory remains
  importable.

### Verification

- Test count increased from 296 to 297.
- Clean base wheel install requires only NumPy, SciPy, Pandas and Typer.
- Dashboard and AI providers remain optional.
- No breaking public API changes in this release.

### Notes

1.0 means the Python contracts are stable. It does not claim production-scale
distributed training or a replacement for PyTorch/scikit-learn.
## 0.8.0 — Compatibility and Performance

### Added

- Compatibility tests for legacy experiment payloads, event JSON, import paths,
  aliases and extras.
- `docs/compatibility.md` with migration notes and deprecation policy.
- `scripts/benchmark_performance.py` and `docs/performance.md`.

### Changed

- K-means now computes pairwise distances with the norm identity, replacing an
  `O(n_samples × n_clusters × n_features)` temporary with an
  `O(n_samples × n_clusters)` matrix. Results are validated against brute force.
- Test count increased from 287 to 296.

### Compatibility

- `visualization`, `dashboard`, `reference`, `dev` and `all` are the supported
  extras; `ui` and `app` remain removed.
- `optimization` remains a US-spelling alias for `optimisation`.
- Old experiment records and event JSON without schema versions load as version 1.
## 0.7.0 — Model Breadth

### Added

- Classical estimators: `KNeighborsClassifier`, `KNeighborsRegressor`,
  `GaussianNB`, `DecisionTreeClassifier`, `RandomForestClassifier`.
- Neural layers: `Embedding`, `Conv2D`, `MaxPool2D`,
  `scaled_dot_product_attention`, `MultiHeadAttention`.
- Finite-difference gradient tests for convolution and attention; embedding
  scatter-add gradient tests; max-pool routing tests.
- Causal-mask test proving future tokens do not affect earlier outputs.
- `examples/model_breadth.py` and two new guides.
- Regression tests for the model `.score()` contract.

### Fixed

- Estimators inherited `BaseModel` before their scoring mixins, so `.score()`
  raised `NotImplementedError`; inheritance order is corrected across all
  classical models.

### Changed

- Test count increased from 270 to 287.
- Conv2D/MaxPool2D are explicit-loop research implementations, not performance
  kernels.
## 0.5.0 — Benchmarking and Statistical Comparison

### Added

- Paired benchmark comparisons by seed with bootstrap confidence intervals,
  paired t-tests and effect size `d_z`.
- Holm–Bonferroni correction within each metric for multiple model comparisons.
- `BenchmarkResults.statistical_compare()` and statistical sections in
  Markdown/HTML reports.
- Timing distributions: mean, median and p95 for fitting/inference, plus mean
  peak memory.
- Benchmark protocol metadata: train/test hashes, metric definitions and an
  environment snapshot.
- ADR 010 and updated benchmarking documentation.

### Changed

- Benchmark text reports show median and p95 timing rather than only means.
- Test count increased from 262 to 270.

### Notes

- Statistical significance is not practical importance.
- Comparisons require the same seed schedule and at least two paired runs.
- Test data remains excluded from model selection.
## 0.4.0 — Research Workflow

### Added

- Typed `EvaluationResult` and `MetricRecord` objects with split identity, task,
  metric direction, sample count and schema version.
- `ClassificationEvaluator`, `RegressionEvaluator` and `ClusteringEvaluator`.
- Evaluation results reject mixed splits and expose summary, markdown, JSON and
  non-scalar details.
- `Experiment.to_manifest()` with code, environment, data, training, evaluation,
  diagnostics and artifact sections.
- `split_manifest()` records per-split size, feature count, content hash and
  discrete class counts.
- `Experiment.record_evaluation` and `record_artifact`.
- `verify_artifact()` for explicit checksum verification.
- SQLite registry schema versioning with rejection of future versions.
- Diagnostic results carry `code`, `limitations` and `schema_version`; analyses
  serialise thresholds.
- ADR 009 and `docs/experiments.md`.

### Fixed

- Model outputs are logits; examples, CLI, facade, verification script and tests
  now apply stable sigmoid before thresholding or computing probability metrics.
- Data-leakage findings based only on a validation-loss gap are medium severity;
  row overlap remains high severity.

### Changed

- Test count increased from 244 to 262.
- Evaluation metrics remain available as functions; typed results are the
  recommended research record.
## 0.3.0 — Python Library Engineering

### Added

- `docs/api/public_api.md` — stable/experimental/internal inventory for every
  public subsystem.
- Public import contract tests that block optional packages and verify the core
  imports without them.
- `visualization` and `dashboard` optional extras with actionable missing-package
  errors.
- Python-only quickstart (`examples/quickstart.py`, `docs/quickstart.md`) covering
  data, training, events, snapshots, evaluation, diagnostics and an experiment
  record without Streamlit or plotting.
- Schema versions for experiments, training events, snapshots, diagnostic reports
  and benchmark results (`schema_version: 1`).
- `math_engine.optimization` compatibility alias for the canonical
  `optimisation` module.
- ADR 008: optional dependency boundaries.

### Changed

- Core dependencies are now NumPy, SciPy, Pandas and Typer. Matplotlib, Plotly,
  Streamlit and Pydantic were removed from the base install.
- The `ui` extra was renamed to `dashboard`; the unused `app` extra was removed.
- Test count increased from 233 to 244.
- The clean base wheel imports, trains and runs gradients with no optional
  packages installed.

### Fixed

- Visualisation helpers now raise an `ImportError` that names the
  `visualization` extra instead of a bare backend error.
- Data-leakage evidence from a validation-loss gap alone is no longer reported as
  high-severity; row overlap remains high-severity evidence.

## 0.2.0 — Interactive Research Lab

This release turns the Phase 1–7 library into a verified, observable research
environment with an optional Streamlit interface.

### Added

**Hardening**

- Explicit target/prediction shape policy (`neural_networks.targets`). The
  previous silent `(n,)` × `(n,1)` broadcast into `(n,n)` is impossible.
- Extreme-logit tests for BCE-with-logits and cross-entropy.
- Property-based tests for sigmoid bounds, softmax distributions, log-sum-exp,
  shape promotion and broadcast gradients.
- Optional scikit-learn reference comparisons for metrics, ROC-AUC, log loss,
  linear regression and logistic accuracy.
- `Trainer.status` / `Trainer.last_error` lifecycle reporting.
- `reset_state()` for SGD, AdaGrad, RMSProp and Adam.
- Whole-repository Ruff/format checks, secret scan and `.env.example`.

**Observability**

- `training.events`: ordered, bounded `EventStream` with run/epoch/batch/
  validation/stop/failure events, subscribers and JSONL persistence.
- `training.recording`: `RecordingPolicy`, `Snapshot` and a byte-bounded
  `SnapshotStore` with checksums and `.npz` export.
- Trainer integration for lifecycle events, optional batch events, and
  weight/gradient/activation snapshots.
- Read-only rendering regression tests (parameters and batch-norm statistics).

**Interactive Research Lab**

- Optional Streamlit app with Home, Math Explorer, Optimisation Lab, Model
  Studio, Diagnosis Lab, Experiment Compare and Assistant.
- Typed facade (`app/services/workbench_facade.py`); pages never import tensor
  internals or recompute metrics.
- Streamlit AppTest coverage for every page, interactions and a full training run.
- `dashboard` extra, `docs/dashboard.md` and `make ui`.

**Assistant**

- `ExperimentProposal` schema: approval is mandatory, status is validated, and
  model-selection evaluations must use train/validation, never the test split.
- Proposal review panel in the dashboard; reviewing never starts training or
  mutates the experiment record.

**Documentation**

- Baseline, Milestone 1, 2 and 3 release evidence.
- Module map and ADRs 001–007.
- Evaluation guidance and observability guide.

### Fixed

- Cross-entropy integer-label gradient sign and mean scaling.
- `plot_loss_surface` now adapts an `Objective` vector function to the scalar
  `f(x, y)` grid.

### Changed

- Test count increased from 144 to 230.
- `Tensor.backward()` recomputes intermediate buffers while accumulating on leaf
  tensors.
- Losses reject incompatible target shapes with `ShapeError`.

### Known limitations

- Small models and synthetic datasets only.
- Diagnostics are heuristics; thresholds require domain calibration.
- No significance tests are embedded in benchmark reports.
- No CNN/RNN/transformer layers, reinforcement learning, distributed training or
  hyperparameter search.
- Dashboard is single-user; no safe training cancellation or job queue.
- The Streamlit app is run from the repository; the wheel ships the library, not
  the launcher pages.

## 0.1.0 — first working release

- Math engine, data engine, classical models, NumPy autograd, layers, losses,
  optimisers, trainer, evaluation, benchmarking, diagnostics, experiments,
  reporting, offline assistant and CLI.
- 144 tests.
