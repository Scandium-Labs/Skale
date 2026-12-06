# Release checklist — 1.2.0 (Classical Completion)

## Gate A — Installability

- [x] Base wheel installs without optional packages.
- [x] Optional extras remain separate.
- [x] Wheel and sdist build.

## Gate B — Algorithm contracts

- [x] `LinearSVC` uses fit/predict/decision_function/score.
- [x] `DecisionTreeRegressor` uses fit/predict/score.
- [x] `GradientBoostingRegressor` uses fit/predict/score and staged predictions.
- [x] Scope documented: linear binary SVM; squared-error regression boosting.

## Gate C — Correctness

- [x] SVM accuracy and reproducibility tested.
- [x] Optional sklearn SVM accuracy comparison.
- [x] Regression tree fit and importances tested.
- [x] Boosting beats linear baseline on nonlinear target.
- [x] Optional sklearn boosting sanity comparison.
- [x] Parameter validation tested.

## Gate D — Release integrity

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Example executes.
- [x] Changelog and release evidence recorded.
- [x] API inventory updated.
