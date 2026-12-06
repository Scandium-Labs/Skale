# Classical model breadth (0.7.0)

All estimators follow the same `fit` / `predict` / `score` contract and return
NumPy arrays.

## K-nearest neighbours

$$
\hat y(x) = \operatorname{mode}\{y_i : x_i \in N_k(x)\}
$$

- `KNeighborsClassifier(n_neighbors, metric=..., p=...)`
- `KNeighborsRegressor(n_neighbors, ...)`

Distances support Euclidean, Manhattan and Minkowski. Ties are broken by a stable
sort and by the first maximum in class order. KNN stores training data rather than
learned weights, so `n_parameters` is 0.

Limitations: prediction cost grows with the training set; features must be scaled;
the metric assumes comparable distance units.

## Gaussian Naive Bayes

$$
P(y=c\mid x) \propto P(y=c)\prod_j \mathcal N(x_j;\mu_{cj},\sigma^2_{cj})
$$

`GaussianNB(var_smoothing=...)` floors variances at a fraction of the global
feature variance. It is fast and interpretable but assumes conditional
independence; correlated features violate the model.

## Decision tree

CART with Gini or entropy impurity:

$$
\text{Gini}=1-\sum_c p_c^2, \qquad H=-\sum_c p_c\log_2 p_c
$$

`DecisionTreeClassifier(max_depth, min_samples_split, min_samples_leaf,
criterion, max_features, seed)`.

- Tested on XOR and moons.
- Exposes normalized `feature_importances_`.
- Depth and leaf constraints are explicit to avoid unconstrained memorization.
- Splits are axis-aligned and greedy; it is not a global optimum.

## Random forest

Bootstrap aggregation with per-split feature subsampling:

$$
\hat y(x)=\operatorname{mode}\{T_b(x)\}_{b=1}^{B}
$$

`RandomForestClassifier(n_estimators, max_depth, max_features="sqrt", seed, ...)`.

Reproducible for a fixed seed. Feature importances are averaged across trees.
Random forests reduce variance but remain an ensemble of greedy trees; they are
not calibrated probabilities by construction.

## Usage

```python
from research_workbench.models import (
    KNeighborsClassifier, GaussianNB,
    DecisionTreeClassifier, RandomForestClassifier,
)
from research_workbench.evaluation import ClassificationEvaluator

model = RandomForestClassifier(n_estimators=100, max_depth=6, seed=42)
model.fit(X_train, y_train)
result = ClassificationEvaluator().evaluate(y_test, model.predict_proba(X_test))
print(result.summary())
```

## Tests

Each estimator has positive and negative tests:

- learned accuracy on synthetic data;
- probability sums;
- parameter validation;
- reproducibility;
- `.score()` contract;
- depth/leaf behaviour for trees.

KNN and GaussianNB are intentionally simple reference implementations; they are
not tuned for benchmark leadership.
