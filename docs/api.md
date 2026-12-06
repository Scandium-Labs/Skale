# API reference

The public surface is intentionally small. Internal modules are documented by docstrings.

## Top level

```python
import research_workbench as rw

rw.__version__
rw.set_seed(42)
rw.environment_snapshot()
```

## Mathematics

```python
from research_workbench.math_engine import (
    Calculus, DerivativeResult, GradientResult, HessianResult,
    gradient_descent, OBJECTIVES, Objective,
    stable_sigmoid, softmax, logsumexp, finite_difference,
    bisection, newton_root, trapezoid, simpson, condition_number,
    normal_pdf, normal_cdf, binomial_pmf, poisson_pmf,
    expectation, variance, bayes_theorem, mle_bernoulli, mle_gaussian,
    describe, covariance, correlation, confidence_interval, bootstrap_ci,
    paired_t_test, welch_t_test, cohens_d,
)
```

### `Calculus`

| Method | Returns |
| --- | --- |
| `derivative(f, point, h=None, method="central")` | `DerivativeResult(point, value, method, h)` |
| `second_derivative(f, point, h=1e-4)` | `DerivativeResult` |
| `gradient(f, point, h=None)` | `GradientResult(point, gradient)` |
| `jacobian(f, point, h=None)` | `ndarray` |
| `hessian(f, point, h=1e-4)` | `HessianResult(point, matrix)` |

### `gradient_descent`

```python
gradient_descent(
    objective="rosenbrock",
    initial_point=None,
    learning_rate=0.01,
    iterations=200,
    method="adam",
    tolerance=1e-9,
    seed=None,
) -> OptimisationResult
```

Methods: `gd`, `momentum`, `nesterov`, `adagrad`, `rmsprop`, `adam`, `adamw`.

## Data

```python
from research_workbench.data import (
    Dataset, make_blobs, make_moons, make_circles, make_regression, make_xor,
    make_imbalanced, train_test_split, stratified_split, KFold,
    StandardScaler, MinMaxScaler, OneHotEncoder,
    validate_dataset, class_balance, check_duplicates, leakage_report,
)
```

`Dataset(X, y=None, feature_names=None, target_name="target", name="dataset")` validates shapes and finiteness.

## Models

```python
from research_workbench.models import (
    LinearRegression, LogisticRegression, KMeans, PCA, Sequential,
)
```

| Model | Key methods |
| --- | --- |
| `LinearRegression(fit_intercept=True, l2=0.0, method="closed_form", learning_rate=0.05, epochs=500)` | `fit`, `predict`, `score`, `equation`, `coefficients` |
| `LogisticRegression(learning_rate=0.1, epochs=1000, l2=0.0, fit_intercept=True, class_weight=None, threshold=0.5)` | `fit`, `predict`, `predict_proba`, `decision_function`, `equation` |
| `KMeans(n_clusters=3, max_iter=300, tol=1e-6, n_init=10, seed=None)` | `fit`, `predict`, `fit_predict`, `cluster_centers_`, `inertia_` |
| `PCA(n_components=None, whiten=False)` | `fit`, `transform`, `inverse_transform`, `explained_variance_ratio_` |

## Neural networks

```python
from research_workbench.neural_networks import (
    Tensor, Parameter, no_grad,
    Module, Sequential,
    Dense, Dropout, Flatten, BatchNorm1d, LayerNorm,
    ReLU, LeakyReLU, Sigmoid, Tanh, ELU, GELU, Softmax,
    MSELoss, MAELoss, HuberLoss, BCELoss, BCEWithLogitsLoss,
    CrossEntropyLoss, HingeLoss, KLDivergenceLoss,
    SGD, Momentum, AdaGrad, RMSProp, Adam, AdamW,
    get_optimizer, clip_grad_norm, get_initializer,
)
```

`Tensor` operations: `+ - * / @ **`, `exp`, `log`, `sqrt`, `abs`, `clip`, `relu`, `sigmoid`, `tanh`, `sum`, `mean`, `max`, `reshape`, `transpose`, `backward`.

## Training

```python
from research_workbench.training import (
    Trainer, History, Callback, EarlyStopping, ProgressLogger,
    EventStream, EventType, TrainingEvent,
    RecordingPolicy, Snapshot, SnapshotStore,
    save_checkpoint, load_checkpoint,
)
```

```python
Trainer(
    model, optimizer, loss,
    metrics=None,              # {"name": fn(y_true, y_pred)}
    callbacks=None,
    grad_clip=None,
    seed=None,
    event_stream=None,         # EventStream
    recording_policy=None,     # RecordingPolicy
    run_id=None,
)
Trainer.fit(X, y, validation_data=None, epochs=100, batch_size=32, shuffle=True, verbose=0)
Trainer.evaluate(X, y) -> {"loss": float, ...metrics}
Trainer.status -> "idle" | "running" | "completed" | "stopped" | "failed"
Trainer.event_stream, Trainer.snapshots, Trainer.snapshot_summary()
```

## Evaluation

```python
from research_workbench.evaluation import (
    accuracy_score, precision_score, recall_score, f1_score,
    specificity_score, balanced_accuracy_score, matthews_corrcoef,
    cohen_kappa, confusion_matrix, log_loss, roc_auc_score,
    average_precision_score, classification_report,
    mean_absolute_error, mean_squared_error, root_mean_squared_error,
    r2_score, median_absolute_error, mean_absolute_percentage_error,
    explained_variance_score, residual_summary,
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score,
    reliability_curve, brier_score, expected_calibration_error,
    paired_t_test, welch_t_test, bootstrap_ci, confidence_interval, cohens_d,
)
```

## Benchmarking

```python
from research_workbench.benchmarking import Benchmark

results = Benchmark(dataset, models, metrics=None, repetitions=5,
                    test_size=0.2, seed=42, warmup=1,
                    measure_memory=True, verbose=False).run()
results.compare()
results.plot()
results.report("benchmark.html")
```

## Diagnostics

```python
from research_workbench.diagnostics import (
    ModelDiagnostics, diagnose, DiagnosticResult, DiagnosticContext,
    DiagnosticsReport, DiagnosticThresholds, Rule, Severity,
    Recommendation, rank_recommendations,
)

ModelDiagnostics(rules=None, thresholds=None).analyze(
    history=None, train_loss=None, val_loss=None,
    *, y_true=None, y_pred=None, y_prob=None,
    train_X=None, test_X=None, activations=None, config=None,
) -> DiagnosticAnalysis
```

`DiagnosticAnalysis` exposes `.report`, `.recommendations`, `.show()`, `.to_dict()`.

## Experiments

```python
from research_workbench.experiments import (
    Experiment, ExperimentTracker, ExperimentRegistry,
    dataset_hash, reproducibility_record, save_artifact, save_json,
    ablation_grid, seed_everything,
)
```

## Reporting

```python
from research_workbench.reporting import build_report

report = build_report(experiment, diagnostics=analysis, benchmark=results)
report.save("report.html")
report.to_markdown()
report.to_json()
```

## Assistant

```python
from research_workbench.assistant import (
    ResearchAssistant, AIProvider, OpenAICompatibleProvider, OllamaProvider,
    explain, list_concepts, propose_experiments, format_proposals,
)
```

## CLI

```bash
rw version
rw doctor
rw explain <topic> [--level intro|definition]
rw diagnose --train <values-or-file> [--val ...] [--json]
rw demo [--output DIR] [--epochs N] [--seed N]
rw benchmark [--repetitions N] [--seed N]
```
