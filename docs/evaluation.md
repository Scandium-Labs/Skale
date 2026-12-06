# Evaluation guidance

The workbench computes metrics; it does not declare one metric universally best.
Metric choice follows the task, the error costs, and whether probabilities
themselves matter.

## Choose by problem

| Problem | Metrics to report | Questions to ask |
| --- | --- | --- |
| Balanced binary classification | accuracy, precision, recall, F1, ROC-AUC, MCC | Are false positives and false negatives equally costly? |
| Imbalanced classification | per-class recall, macro-F1, PR-AUC, balanced accuracy, MCC | Which class matters, and what is the cost of each error type? |
| Probabilistic classification | log loss, Brier score, calibration curve, ECE | Are the probabilities used downstream, or only the labels? |
| Regression | MAE, RMSE, R², residual summary | Are large errors disproportionately costly? Are units interpretable? |
| Clustering with labels | adjusted Rand index, normalized mutual information | Do the label semantics match the clustering objective? |
| Clustering without labels | silhouette, Davies–Bouldin, Calinski–Harabasz | Do the metric assumptions (spherical, equal variance) fit the geometry? |

## Metric limitations

- **Accuracy** is dominated by the majority class under imbalance.
- **ROC-AUC** can look good while precision–recall behaviour remains poor on
  heavily imbalanced data.
- **PR-AUC** depends on the positive class and the prevalence; do not compare
  values across datasets with different priors.
- **MAPE** is undefined or unstable around zero targets; the implementation
  floors the denominator and reports the fraction of near-zero targets in
  `residual_summary`.
- **R²** can be negative; it is not bounded below by zero.
- **Silhouette** is undefined for a single cluster and penalises non-convex
  geometry.
- **Adjusted Rand index / NMI** require ground-truth labels and are not
  internal clustering quality measures.

## Calibration

A classifier can be accurate and badly calibrated. Use `reliability_curve`,
`brier_score` and `expected_calibration_error`. Calibrate on validation data and
report on test data; never fit calibration parameters on the test split.

## Splits and selection

1. Split before fitting any preprocessing.
2. Fit scalers and encoders on the training split only.
3. Select models and thresholds on validation data.
4. Evaluate once on the test split.
5. Report the split identifiers and metric definitions with every number.

## Statistical caution

Mean and standard deviation across seeds are descriptive. They are not evidence
of significance. The workbench provides `paired_t_test`, `welch_t_test`,
`bootstrap_ci` and `cohens_d`; use a paired test only when the same splits and
samples are used, and report effect size alongside p-values.

## Diagnostics vs evaluation

Evaluation answers *how well*. Diagnostics answers *what pattern in the recorded
evidence suggests a problem*. Neither proves a cause. A recommendation is
validated only by a new run measured under the same protocol.

## Typed evaluators (0.4.0)

Metrics return numbers; `EvaluationResult` carries the context those numbers
need in order to be interpreted.

```python
from research_workbench.evaluation import ClassificationEvaluator

result = ClassificationEvaluator(threshold=0.5).evaluate(
    y_test,
    model_probabilities,
    split="test",
    metadata={"model": "mlp", "seed": 42},
)

print(result.summary())
print(result["accuracy"], result["roc_auc"])
result.to_json()
```

Every `MetricRecord` records:

- metric name and value;
- split (`train`, `validation`, `test`, `external`);
- task (`classification`, `regression`, `clustering`);
- whether higher is better;
- sample count and optional notes.

`EvaluationResult` rejects a metric whose split differs from the result split, so
a single object cannot silently mix validation and test numbers.

Available evaluators:

| Evaluator | Required input | Details |
| --- | --- | --- |
| `ClassificationEvaluator` | labels and probabilities or predictions | confusion matrix, classification report, calibration curve |
| `RegressionEvaluator` | targets and predictions | residual summary, zero-target warning |
| `ClusteringEvaluator` | features and labels, optional truth | cluster sizes; ARI/NMI only with truth |

### Interpreting a result

- `result.summary()` is human-readable.
- `result.to_dict()` is JSON-compatible and includes `schema_version`.
- `result.warnings` records skipped or unstable metrics (single class, zero
  targets, missing probabilities).
- `result.details` holds non-scalar evidence such as confusion matrices.

Do not compare metrics across different splits. Do not use test-set results for
model selection.

## Experiment attachment

```python
experiment.record_evaluation(result)
manifest = experiment.to_manifest()
```

The manifest stores the evaluation under `evaluation.results`, alongside the
legacy flat `metrics` mapping.
