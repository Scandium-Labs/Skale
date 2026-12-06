# Research protocols and evaluation integrity (1.9.0)

Evaluation is only meaningful when the split, metric inputs and selection protocol
are explicit.

## Group-aware splits

```python
from research_workbench.data import GroupKFold, GroupShuffleSplit

folds = GroupKFold(n_splits=5, seed=42).split(X, groups=group_ids)
train_idx, test_idx = GroupShuffleSplit(test_size=0.2, seed=42).split(X, groups=group_ids)
```

Rows sharing a group never cross partitions. Groups are required; missing group
vectors fail clearly. This protects against group overlap under the declared group
definition only.

## Time-aware splits

```python
from research_workbench.data import TimeSeriesSplit

for train_idx, test_idx in TimeSeriesSplit(n_splits=5, test_size=30, gap=3).split(
    X, timestamps=timestamps
):
    ...
```

- expanding-window only;
- training rows precede evaluation rows;
- a row gap is respected;
- timestamps are sorted stably, so duplicate-time behaviour is deterministic;
- chronological splitting does not prevent entity or feature leakage.

## Nested cross-validation

```python
from research_workbench.evaluation import nested_cross_validate

result = nested_cross_validate(
    estimator_factory=lambda n_neighbors: KNeighborsClassifier(n_neighbors=n_neighbors),
    param_grid={"n_neighbors": [1, 3, 5, 9]},
    X=X, y=y,
    outer_splits=5,
    inner_splits=3,
    seed=42,
)
print(result.summary())
```

- inner folds select parameters;
- outer folds estimate performance;
- outer test folds never enter the inner search;
- selected parameters and inner/outer scores are retained separately.

## Threshold selection

```python
from research_workbench.evaluation import ThresholdSelector

selector = ThresholdSelector(objective="f1", candidates=101, min_recall=0.8)
selection = selector.fit(y_validation, validation_probabilities, split="validation")
labels = selection.apply(test_probabilities)
```

`split="test"` is rejected. Objectives are `f1`, `precision` and `recall`, with
optional minimum recall/precision constraints. A threshold is an application
decision, not an intrinsic model property.

## Probability calibration

```python
from research_workbench.models import CalibratedClassifier

calibrated = CalibratedClassifier(
    lambda: LogisticRegression(learning_rate=0.5, epochs=300),
    method="sigmoid", cv=5, seed=42,
).fit(X_train, y_train)
probabilities = calibrated.predict_proba(X_validation)
```

The sigmoid calibrator is fitted on out-of-fold training scores. Test labels are
not used. Only sigmoid (Platt) calibration is implemented; isotonic calibration is
deferred.

## Metric semantics

`MetricRecord` records input kind (`label`, `probability`, `continuous`, `labels`),
averaging, positive label and decision threshold where applicable. AUC/log-loss
expect probabilities/scores; accuracy/precision/recall/F1 use thresholded labels.

## Limits

- Calibration on one split does not guarantee calibration under distribution shift.
- Nested CV reduces, but does not eliminate, selection bias.
- Group/time splitting is only as correct as the declared group/timestamp columns.
- Test data must remain untouched until final evaluation.
