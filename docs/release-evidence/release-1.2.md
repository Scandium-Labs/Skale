# Release evidence — 1.2.0

Date: 2026-12-06  
Branch: `feat/assistant-context-api`  
Baseline: `ed31ccb` (1.1.0, 312 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **322 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile / secret scan | clean |
| `examples/classical_completion.py` | executes |
| Wheel + sdist | built |
| Clean venv install | version 1.2.0 |
| Optional packages absent | Streamlit, Matplotlib, Plotly, Torch, sklearn |

## Linear SVM

- Binary linear hinge-loss SVM with L2 regularisation.
- `decision_function`, labels, `loss_history_`, `.score()`.
- Reproducible; parameter validation.
- Optional sklearn linear-SVM accuracy comparison on separable blobs.

Scope: linear/binary only. No RBF kernel, multiclass SVC or SVR.

## Gradient boosting regression

- New `DecisionTreeRegressor` with squared-error CART splits.
- `GradientBoostingRegressor` with shrinkage, subsampling, staged predictions
  and feature importances.
- On a smooth nonlinear target: RMSE 0.0484 versus 0.5176 for linear regression.
- Optional sklearn gradient-boosting sanity comparison.

Scope: squared-error regression only. No classification, early stopping or
quantile/Huber loss.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/unit/test_svm_boosting.py` | 8 |
| `tests/numerical/test_svm_boosting_reference.py` | 2 |
| **Total suite** | **322** |

## Known limitations

- Linear SVM only; no kernel or multiclass SVC/SVR.
- Boosting lacks validation-based early stopping and classification objectives.
- Reference comparisons validate behaviour range, not coefficient identity.
