# Release checklist — 1.7.0 (Scientific Reliability)

## Gate A — Correctness

- [x] Correctness matrix maps components to tests.
- [x] Broadcast/batched/reduction/stack/getitem gradients covered.
- [x] Extreme logits, conditioning, zero variance, constant targets tested.
- [x] Fully masked attention fails clearly.
- [x] Long recurrent sequences remain finite.
- [x] Pipeline fit/transform separation tested.

## Gate B — Reproducibility

- [x] Seed repeatability tested.
- [x] Independent generators tested.
- [x] Model initialisation tested.
- [x] Splits and split manifests deterministic.
- [x] Train-only scaler statistics tested.
- [x] Benchmark and k-means seeded repeatability tested.

## Gate C — Public contracts

- [x] Stable signatures protected.
- [x] Imports/optional dependencies/schemas/compatibility tests pass.
- [x] No stable signature drift.

## Gate D — Release integrity

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Wheel/sdist build and pass twine.
- [x] Clean install works.
- [x] Changelog and release evidence recorded.
