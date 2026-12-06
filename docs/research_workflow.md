# Research workflow: cross-validation, interpretability and robustness

## Cross-validation

```python
from research_workbench.evaluation import cross_validate

result = cross_validate(
    lambda: LogisticRegression(learning_rate=0.5, epochs=300),
    X_scaled, y,
    n_splits=5,
    seed=42,
)
print(result.summary())
```

- shuffles with a recorded seed;
- fits a fresh estimator per fold;
- accepts custom metrics;
- returns per-fold values, mean and sample standard deviation;
- never fits preprocessing on the full dataset — fit scalers inside the model
  pipeline or per fold.

Cross-validation reduces single-split noise but does not replace an untouched
test set for final reporting.

## Permutation importance

```python
from research_workbench.interpretability import permutation_importance

importance = permutation_importance(
    model, X, y, metric=accuracy_score,
    n_repeats=5, seed=0, feature_names=feature_names,
)
print(importance.summary())
```

Each feature is shuffled and the metric degradation is measured. Positive values
mean the feature mattered for a higher-is-better metric. Correlated features share
importance; this is not causal attribution.

## Partial dependence

```python
from research_workbench.interpretability import partial_dependence

dependence = partial_dependence(
    model, X, feature=0, n_points=20, response="predict_proba"
)
```

The feature is swept over a grid while other features stay fixed, and predictions
are averaged. This shows the model's marginal behaviour, not a causal effect.

## Noise robustness

```python
from research_workbench.evaluation import noise_robustness

robustness = noise_robustness(
    model, X_scaled, y, accuracy_score,
    noise_std=0.4, n_repeats=5, seed=0,
)
print(robustness.summary())
```

Additive Gaussian feature noise is applied repeatedly. The result records clean
performance, noisy mean/std and relative drop. Standardise features first; one
noise level is a screen, not a full robustness audit.

## Reporting limits

- Single-dataset results do not establish generalisation.
- Permutation and partial dependence are model-agnostic approximations.
- Robustness is tested under one perturbation family, not all shifts.
- Report seeds, metric direction and split identity with every number.


## Missing values and distribution shift

```python
from research_workbench.evaluation import (
    missing_value_robustness,
    distribution_shift_evaluation,
)

missing = missing_value_robustness(
    model, X_scaled, y, accuracy_score,
    missing_fraction=0.2, n_repeats=3, seed=0,
)
shift = distribution_shift_evaluation(
    model, X_reference, y_reference, X_shifted, y_shifted, accuracy_score,
)
```

- Missing-value robustness replaces random entries with a configurable fill value
  and reports the metric drop.
- Distribution-shift evaluation compares one model on reference and shifted
  samples. The cause/type of shift is not inferred.
- Neither method is an adversarial attack. Adversarial evaluation is deferred
  until a threat model is specified.
