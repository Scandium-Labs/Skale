# Release checklist — 1.9.0 (Research Protocols)

## Gate A — Splits

- [x] Groups never cross GroupKFold/GroupShuffleSplit partitions.
- [x] Group splits deterministic and validated.
- [x] TimeSeriesSplit respects chronology and gap.
- [x] Invalid groups/timestamps fail clearly.

## Gate B — Selection integrity

- [x] Nested CV separates inner selection and outer estimate.
- [x] Outer test folds are not used in grid search.
- [x] Threshold selection rejects test split.
- [x] Calibration uses out-of-fold training scores.

## Gate C — Metric semantics

- [x] Input kind recorded for label/probability/continuous metrics.
- [x] Averaging/positive label/threshold recorded.
- [x] Serialization round-trips semantics.
- [x] Logistic/probability distinctions preserved.

## Gate D — Release integrity

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Wheel/sdist build and pass twine.
- [x] Clean install works.
- [x] Changelog and release evidence recorded.
