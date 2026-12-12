# Public API inventory

Status definitions:

- **stable** — documented contract; 1.x breaking changes require a major
  release and, where practical, a deprecation period.
- **experimental** — usable, but the schema or signature may change in a minor
  release. Do not build long-lived integrations on it without pinning.
- **internal** — implementation detail. Importing it is unsupported.
- **deprecated** — still works; slated for removal.

## Top level

From 1.0, `skale` is the primary import namespace. `research_workbench` is a
compatibility shim exposing the same modules and objects.

| Entry point | Status |
| --- | --- |
| `skale.__version__` / `research_workbench.__version__` | stable |
| `skale.set_seed` / `research_workbench.set_seed` | stable |
| `skale.environment_snapshot` | stable |
| `skale.WorkbenchConfig` | experimental |
| `skale.<subsystem>` module exports | see below |

## `math_engine`

| Entry point | Status |
| --- | --- |
| `Calculus`, `DerivativeResult`, `GradientResult`, `HessianResult` | stable |
| `tangent_line`, `numerical_gradient_check` | stable |
| `stable_sigmoid`, `softmax`, `logsumexp` | stable |
| `finite_difference`, `central_difference`, `gradient`, `jacobian`, `hessian` | stable |
| `bisection`, `newton_root`, `trapezoid`, `simpson`, `condition_number`, `float_info` | stable |
| `linear_regression_normal_equation`, `matmul`, `svd`, `eigendecomposition`, `norms`, `distance`, `projection` | stable |
| `normal_pdf`, `normal_cdf`, `bayes_theorem`, `expectation`, `variance`, `mle_*` | stable |
| `describe`, `covariance`, `correlation`, `confidence_interval`, `bootstrap_ci`, `paired_t_test`, `welch_t_test`, `cohens_d` | stable |
| `OBJECTIVES`, `Objective`, `get_objective`, `gradient_descent`, `OptimisationResult` | stable |
| `math_engine.optimisation` | stable canonical module |
| `math_engine.optimization` | compatibility alias |
| `math_engine.numerical.DerivativeResult` internals | internal |

Canonical spelling: **optimisation** (module), while neural-network optimiser
classes live under `neural_networks.optimizers` because they operate on tensors.
The US-spelling module alias exists for compatibility.

## `data`

| Entry point | Status |
| --- | --- |
| `Dataset`, `from_arrays`, `load_csv` | stable |
| `train_test_split`, `stratified_split`, `KFold`, `GroupKFold`, `GroupShuffleSplit`, `TimeSeriesSplit`, `Split` | stable |
| `StandardScaler`, `MinMaxScaler`, `OneHotEncoder`, `Pipeline` | stable |
| `make_blobs`, `make_moons`, `make_circles`, `make_regression`, `make_xor`, `make_imbalanced` | stable |
| `validate_dataset`, `class_balance`, `check_duplicates`, `leakage_report`, `ValidationReport` | stable |
| `data.loaders` Pandas-specific error paths | internal detail |

`load_csv` imports Pandas lazily. Pandas is a core dependency today but is only
required for CSV loading.

## `models`

| Entry point | Status |
| --- | --- |
| `LinearRegression`, `LogisticRegression` | stable |
| `KMeans`, `PCA` | stable |
| `KNeighborsClassifier`, `KNeighborsRegressor` | stable |
| `GaussianNB` | stable |
| `CalibratedClassifier` | stable (sigmoid calibration only) |
| `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier` | stable |
| `LinearSVC` | stable (binary linear scope) |
| `GradientBoostingRegressor` | stable (squared-error regression scope) |
| `Sequential` (re-export) | stable |
| `RegressionHistory`, `LogisticHistory`, `KMeansHistory` | stable (history attributes are part of the result contract) |

## `neural_networks`

| Entry point | Status |
| --- | --- |
| `Tensor`, `Parameter`, `no_grad`, `grad_enabled` | stable |
| `Module`, `Sequential` | stable |
| `Dense`, `Dropout`, `Flatten`, `BatchNorm1d`, `LayerNorm` | stable |
| `Embedding` | stable |
| `Conv2D`, `MaxPool2D` | stable, explicit-loop research implementation |
| `scaled_dot_product_attention`, `MultiHeadAttention` | stable |
| `PositionalEncoding`, `PositionwiseFeedForward` | stable |
| `TransformerEncoderBlock`, `TransformerEncoder` | stable |
| `TransformerDecoderBlock`, `TransformerDecoder` | stable |
| `RNNCell`, `GRUCell`, `LSTMCell`, `RNN` | stable (Python-loop research implementation) |
| `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `ELU`, `GELU`, `Softmax` and functional forms | stable |
| `MSELoss`, `MAELoss`, `HuberLoss`, `BCELoss`, `BCEWithLogitsLoss`, `CrossEntropyLoss`, `HingeLoss`, `KLDivergenceLoss` | stable |
| `SGD`, `Momentum`, `AdaGrad`, `RMSProp`, `Adam`, `AdamW`, `get_optimizer`, `clip_grad_norm` | stable |
| `INITIALIZERS`, `get_initializer` | stable |
| `align_target`, `aligned_shape`, `prepare_targets` | stable (target-shape policy) |
| `graph_description`, `topological_order` | experimental inspection helpers |
| `Tensor._prev`, `Tensor._backward`, `Tensor.grad` semantics | internal except `grad` accumulation semantics, which are documented |
| `neural_networks.targets.aligned_shape` implementation details | internal; use the exported functions |

## `training`

| Entry point | Status |
| --- | --- |
| `Trainer`, `History` | stable |
| `Callback`, `EarlyStopping`, `ProgressLogger` | stable |
| `Checkpoint`, `save_checkpoint`, `load_checkpoint` | stable |
| `EventStream`, `EventType`, `TrainingEvent` | stable (schema v1) |
| `RecordingPolicy`, `Snapshot`, `SnapshotStore` | stable (schema v1) |
| `Trainer.event_stream`, `Trainer.snapshots`, `Trainer.status`, `Trainer.last_error` | stable; payloads versioned (schema v1) |
| `training.events` JSONL format | stable, versioned |
| `training.recording` NPZ layout | stable, versioned |

Events and snapshots are versioned (`schema_version: 1`). A future schema change
must reject unsupported versions rather than silently reinterpret data.

## `evaluation`

| Entry point | Status |
| --- | --- |
| classification metrics (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `average_precision_score`, `log_loss`, `confusion_matrix`, `classification_report`, `matthews_corrcoef`, `cohen_kappa`, `balanced_accuracy_score`, `specificity_score`) | stable |
| regression metrics (`mean_absolute_error`, `mean_squared_error`, `root_mean_squared_error`, `r2_score`, `median_absolute_error`, `mean_absolute_percentage_error`, `explained_variance_score`, `residual_summary`) | stable |
| clustering metrics (`silhouette_score`, `davies_bouldin_score`, `calinski_harabasz_score`, `adjusted_rand_score`, `normalized_mutual_info_score`) | stable |
| calibration (`reliability_curve`, `brier_score`, `expected_calibration_error`, `maximum_calibration_error`, `CalibrationCurve`) | stable |
| `cross_validate`, `CrossValidationResult` | stable |
| `nested_cross_validate`, `NestedCVResult` | stable |
| `ThresholdSelector`, `ThresholdSelection` | stable |
| `missing_value_robustness`, `distribution_shift_evaluation`, `ShiftResult` | stable |
| `noise_robustness`, `RobustnessResult` | stable |
| statistical tests (`paired_t_test`, `welch_t_test`, `bootstrap_ci`, `confidence_interval`, `cohens_d`) | stable |

`EvaluationResult`, `MetricRecord`, `ClassificationEvaluator`,
`RegressionEvaluator` and `ClusteringEvaluator` are stable as of 0.4.0. Results
carry split identity, task, metric direction, sample count and schema version.

## `diagnostics`

| Entry point | Status |
| --- | --- |
| `ModelDiagnostics`, `diagnose`, `DiagnosticAnalysis` | stable |
| `DiagnosticResult`, `DiagnosticsReport`, `DiagnosticContext`, `DiagnosticThresholds` | stable |
| `Severity`, `Rule` (extension interface) | stable |
| built-in rules | stable behaviour; rule names may be added |
| `Recommendation`, `rank_recommendations` | experimental |
| `DiagnosticsReport.to_dict()` | stable with `schema_version: 1` |
| threshold numeric defaults | experimental; calibrate per task |

## `experiments`

| Entry point | Status |
| --- | --- |
| `Experiment`, `new_experiment_id`, `utc_now` | stable (`schema_version: 1`) |
| `Experiment.to_manifest()` | stable (`schema_version: 1`) |
| `compare_split_manifests` | stable |
| `Experiment.record_evaluation`, `Experiment.record_artifact` | stable |
| `split_manifest` | stable |
| `verify_artifact` | stable |
| `ExperimentTracker`, `ExperimentRegistry` | stable; SQLite schema is internal |
| `dataset_hash`, `config_snapshot`, `reproducibility_record`, `seed_everything` | stable |
| `save_artifact`, `save_array`, `save_json`, `artifact_checksum`, `Artifact` | stable |
| `ablation_grid` | experimental |
| `grid_search`, `random_search`, `SearchResult` | stable |
| SQLite table definitions and JSON columns | internal |

## `benchmarking`

| Entry point | Status |
| --- | --- |
| `Benchmark`, `BenchmarkResults`, `ModelRun`, `default_metrics` | stable |
| `BenchmarkResults.compare`, `.plot`, `.report`, `.to_dict` | stable; JSON includes `schema_version: 1` |
| `BenchmarkResults.statistical_compare`, `.timing_summary` | stable |
| `StatisticalComparison`, `ModelComparison` | stable (assumptions documented) |
| `paired_difference_statistics`, `holm_bonferroni`, `compare_models` | stable (assumptions documented) |
| Protocol hashes, metric definitions, environment snapshot | stable fields |
| Statistical significance semantics | documented; not practical importance |
| timing/memory fields | stable; semantics documented as machine-load sensitive |
| `BenchmarkProtocol`, `MetricSpec` | stable (1.13.0) |
| `BenchmarkCase`, `BenchmarkSuite` | stable (1.13.0) |
| `run_suite`, `SuiteRun`, `CaseResult` | stable (1.13.0) |
| `load_run`, `exact_match_scorer`, `label_accuracy_scorer`, `describe_model` | stable (1.13.0) |
| Protocol/suite hashes and run `schema_version: 1` | stable |
| Model adapter registry | experimental future surface (1.14.0) |

## `visualization`

| Entry point | Status |
| --- | --- |
| plotting functions exported from `research_workbench.visualization` | stable API; backends optional |
| Matplotlib/Plotly imports | optional (`visualization` extra), loaded at call time |
| returned Matplotlib/Plotly objects | backend-native; no Streamlit objects |
| `visualization._deps` | internal |

## `assistant`

| Entry point | Status |
| --- | --- |
| `ResearchAssistant`, offline `explain`/`list_concepts` | stable |
| `build_experiment_context`, `AssistantContextBuilder`, `ExperimentContext` | stable read-only context |
| `AssistantExplanation`, `AssistantObservation`, `validate_explanation` | experimental (optional assistant) |
| `AssistantResponseError` | stable error contract |
| `AIProvider`, `Message`, `NullProvider` | stable interface |
| `OpenAICompatibleProvider`, `OllamaProvider` | experimental adapters |
| context builders (`model_evidence`, `history_evidence`, `experiment_evidence`, `diagnostics_evidence`) | experimental |
| `ExperimentProposal`, `proposals_from_experiment`, `validate_proposal` | experimental (safety rules stable) |
| `propose_experiments`, `format_proposals` | stable legacy convenience; prefer `ExperimentProposal` for review workflows |
| provider SDKs | never imported by core |

## `reporting`

| Entry point | Status |
| --- | --- |
| `build_report`, `ExperimentReport` | stable |
| `render_experiment_markdown`, `render_experiment_html`, `render_json` | stable |
| `render_model_card`, `save_model_card` | stable |
| `to_serialisable` | experimental helper |

## `cli`

| Command | Status |
| --- | --- |
| `skale version`, `skale doctor`, `skale explain`, `skale diagnose`, `skale demo`, `skale benchmark` (`rw` remains an alias) | stable |
| CLI output formatting | not a stable machine-readable contract except `--json` |

## Internal-only modules

- `neural_networks.tensor` graph internals (`_prev`, `_backward`).
- `neural_networks.graph` beyond the two exported helpers.
- `diagnostics.rules` internal helper functions.
- `experiments.tracker` SQLite statements.
- `benchmarking.reports` renderers (use `results.report`).
- `visualization._deps`.
- `assistant.providers` transport details beyond the documented classes.

## Compatibility notes for 0.3.0

- Core dependencies no longer include Matplotlib, Plotly or Streamlit.
- The `ui` extra was renamed to `dashboard`. The `app` extra was removed.
- `optimization` is a compatibility alias for `optimisation`.
- `propose_experiments` is retained but `ExperimentProposal` is the preferred
  record for review workflows.

## Compatibility notes for 0.4.0

- Evaluation now has typed `EvaluationResult` and `MetricRecord` objects.
- Experiment records carry `package_version`, `split_manifest`, `artifacts`,
  `evaluations` and `parent_experiment_id`.
- The registry records `schema_version` and rejects unsupported versions.
- Artifact integrity is explicit through `verify_artifact`.


## Compatibility notes for 0.5.0

- Benchmark reports can include paired statistical comparisons when a baseline
  model is supplied.
- Timing summaries use median/p95 in addition to means.
- Protocol metadata records split hashes, metric definitions and environment.


## Compatibility notes for 0.7.0

- Added KNN, Gaussian NB, decision tree and random forest estimators.
- Added Embedding, Conv2D, MaxPool2D and attention layers.
- Corrected `.score()` inheritance across all classical estimators.
- Convolution and pooling use Python loops; they are correctness-first, not
  performance kernels.


## Compatibility notes for 0.8.0

- K-means distance computation uses the norm identity; results are validated
  against brute force.
- Legacy experiment/event JSON and import paths are covered by compatibility
  tests.
- Supported extras are `visualization`, `dashboard`, `reference`, `dev`, `all`.
- Performance is correctness-first; Conv2D/MaxPool2D remain loop-based.


## Compatibility notes for 1.0.0

- Core workflow, result schemas, event/snapshot model and documented extension
  interfaces are stable.
- Optional assistant context/proposals and the dashboard remain experimental.
- `docs/stability.md` defines the stability tiers and support matrix.


## Compatibility notes for 1.1.0

- Added read-only experiment context, redaction and size limits.
- Added validated structured explanations and `AssistantResponseError`.
- Provider output is rejected when malformed; provider failures stay distinct.
- Core package still makes no network calls and requires no AI dependency.


## Compatibility notes for 1.2.0

- Added `LinearSVC`, `DecisionTreeRegressor` and `GradientBoostingRegressor`.
- SVM scope is binary and linear; kernel/multiclass SVC and SVR are not included.
- Boosting scope is squared-error regression; no classification/early stopping yet.


## Compatibility notes for 1.3.0

- Added positional encoding, position-wise feed-forward, encoder block and
  encoder stack.
- Transformer blocks are pre-norm residual components, not a complete language
  model.
- Recurrent layers and decoder/cross-attention remain deferred.


## `interpretability`

| Entry point | Status |
| --- | --- |
| `permutation_importance`, `PermutationImportance` | stable |
| `partial_dependence`, `PartialDependence` | stable |
| `integrated_gradients`, `IntegratedGradientsResult` | stable (differentiable Tensor models) |
| causal or SHAP-style attribution | not implemented |

## `rl`

| Entry point | Status |
| --- | --- |
| `GridWorld` | stable, deterministic tabular environment |
| `value_iteration`, `policy_iteration` | stable |
| `q_learning`, `sarsa`, `run_policy` | stable |
| deep RL / function approximation | not implemented |

## Compatibility notes for 1.4.0

- Added cross-validation, model-agnostic interpretability and noise robustness.
- Added tabular RL foundations; scope is finite deterministic grid worlds.
- Interpretability is not causal; robustness is one perturbation family.


## Compatibility notes for 1.5.0

- Added recurrent layers (RNN/GRU/LSTM), decoder/cross-attention, grid/random
  search and extended robustness checks.
- Recurrent layers use Python sequence loops; not optimised for long sequences.
- Search uses cross-validation; test data is never used for selection.
- Robustness remains perturbation-family specific; adversarial attacks are
  deferred.


## Compatibility notes for 1.6.0

- Added evidence-based model cards and split-manifest comparison.
- Model cards format recorded evidence only; they do not compute metrics or claim
  causality.


## Compatibility notes for 1.7.0

- `Pipeline` now implements feature-array fit/transform semantics; the previous
  implementation was unusable with the bundled scalers.
- Fully masked attention queries raise `ValueError` instead of returning NaNs.
- No stable public signatures changed; stable-signature tests now protect them.


## Compatibility notes for 1.8.0

- Added Integrated Gradients for differentiable workbench models.
- Attribution requires an explicit baseline and target output; it is not causal.
- Model parameters and training mode are restored after attribution.


## Compatibility notes for 1.9.0

- Added group/time splitters, nested CV, threshold selection and sigmoid
  calibration.
- Metric records now state input semantics where applicable.
- Threshold selection rejects the test split.
- Nested CV is in-process K-fold; calibration is sigmoid-only.


## `serialization` (added in 1.11.0)

| Entry point | Status |
| --- | --- |
| `save_model`, `load_model` | stable |
| `save_checkpoint`, `load_checkpoint` | stable |
| `ARCHIVE_SCHEMA_VERSION`, `CHECKPOINT_SCHEMA_VERSION` | stable |
| `skale.exceptions.ModelArchiveError` / `research_workbench.exceptions.ModelArchiveError` | stable |
| Internal archive/checkpoint helper functions | internal |


> The compatibility notes for 1.10.0–1.13.0 describe the pre-rename
> `research_workbench` lineage. They are not `skale.ai` releases; see
> [compatibility.md](../compatibility.md) for the current 1.x policy.

## Compatibility notes for 1.10.0

- `DecisionTreeClassifier` split search uses cumulative class counts.
- The chosen split is tested against a brute-force reference for Gini and entropy.
- Benchmark timings are machine-dependent and are not API or CI thresholds.


## Compatibility notes for 1.11.0

- Added data-only `.rwmodel` inference archives and `.rwcheckpoint` training
  checkpoints under `research_workbench.serialization`.
- Loading never unpickles objects or imports classes from archive contents.
- Schema version 1 supports `Sequential` models only.
- Checkpoints do not store architecture; construct a compatible model first.
- The legacy `.npz` helpers in `research_workbench.training` remain functional.


## Compatibility notes for 1.12.0

- No public symbol was renamed.
- Distribution, import namespace and CLI remain `ai-research-workbench`,
  `research_workbench` and `rw`.
- Extension guides document the stable contracts for estimators, layers,
  optimisers, metrics, diagnostics, benchmarks, visualisers and assistant
  providers.
- External-install verification and the CI extras matrix are developer tooling,
  not package API.
- Legacy `.npz` training checkpoints remain supported; new code should prefer
  `research_workbench.serialization`.


## Compatibility notes for 1.13.0

- Added a versioned benchmark protocol/suite layer in
  `research_workbench.benchmarking`.
- Existing `Benchmark`, `BenchmarkResults` and statistical comparison APIs are
  unchanged.
- `SuiteRun` records use `schema_version: 1`; unknown versions fail explicitly.
- Aggregate metrics are descriptive; no confidence intervals or
  between-repetition variance decomposition in 1.13.0.
- `timeout_seconds` is recorded metadata, not enforced cancellation.
- No model adapters or domain benchmark packs shipped in 1.13.0.


## Compatibility notes for 1.0.0

- Primary distribution: `skale.ai`; primary import: `skale`; primary CLI: `skale`.
- Compatibility shims: distribution `ai-research-workbench` may still be installed
  from earlier releases; `import research_workbench` and `rw` continue to work
  against the same modules.
- Capability-aware adapters are exported from `skale.adapters` /
  `research_workbench.adapters`.
- `BenchmarkProtocol` gained `required_capabilities`; suites that require
  activations/gradients reject adapters that cannot provide them.
- No experiment, event, snapshot, `.rwmodel` or `.rwcheckpoint` schema changed.
