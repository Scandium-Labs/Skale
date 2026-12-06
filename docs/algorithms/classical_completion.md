# Classical completion (1.2.0)

This release adds two deliberately scoped algorithms. It does not claim a full
SVM or boosting library.

## Linear SVM

`LinearSVC` implements a binary, linear, L2-regularised hinge-loss SVM:

$$
\min_{w,b}\ \frac{1}{2}\|w\|^2 + \frac{C}{n}\sum_i \max(0, 1-y_i(w^\top x_i+b))
$$

Training uses full-batch subgradient descent. The implementation exposes:

- `decision_function(X)` for raw margins;
- `predict(X)` for class labels;
- `loss_history_` for the objective trace.

Scope and limitations:

- binary only;
- linear only (no RBF/polynomial kernel);
- no multiclass SVC or SVR;
- no SMO/dual solver;
- feature scaling is important;
- `C` controls the margin/regularisation trade-off.

Reference comparison: on separable blobs, accuracy is compared with scikit-learn's
linear SVM under a matched linear/hinge configuration. Exact coefficients are not
required to match.

## Regression trees and gradient boosting

`DecisionTreeRegressor` is a CART tree using squared-error reduction.

`GradientBoostingRegressor` fits shallow regression trees sequentially to the
negative gradient (residuals):

$$
F_0 = \bar y,\qquad
F_m(x) = F_{m-1}(x) + \eta\,h_m(x)
$$

where `h_m` is fit to `y − F_{m-1}(x)`.

Features:

- `n_estimators`, `learning_rate`, tree depth/leaf constraints;
- `subsample` for stochastic boosting;
- `train_loss_` and `staged_predict`;
- averaged feature importances.

Scope and limitations:

- squared-error regression only;
- no classification objective/link function;
- no early stopping or validation monitoring;
- no quantile/Huber loss;
- shallow trees are recommended for smooth targets.

## Example

```bash
python examples/classical_completion.py
```

It compares logistic regression and linear SVM in a repeated-seed benchmark, then
compares linear regression with gradient boosting on a smooth nonlinear target.

## Tests

- SVM accuracy, decision scores, reproducibility and parameter validation.
- Optional scikit-learn linear-SVM accuracy comparison.
- Regression-tree fit and feature importances.
- Boosting beats a linear baseline on a nonlinear target.
- Reproducibility, staged predictions, subsampling and validation.
- Optional scikit-learn gradient-boosting sanity comparison (both must reach a
  reasonable error range; implementations need not be identical).
