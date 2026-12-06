# Release checklist — 1.8.0 (Integrated Gradients)

## Gate A — Attribution contract

- [x] Baseline, target and steps are explicit.
- [x] Attribution shape matches input shape.
- [x] Per-sample completeness error reported.
- [x] Result serialises and summarises.
- [x] Model parameters, gradients and mode are restored.

## Gate B — Correctness

- [x] Linear attribution matches closed form.
- [x] Deterministic under fixed configuration.
- [x] Multiclass target selection tested.
- [x] Invalid steps/baseline/target/model rejected.
- [x] Nonlinear attribution finite.

## Gate C — Scope honesty

- [x] Documented as baseline-relative, not causal.
- [x] SHAP and attention-as-explanation explicitly deferred.
- [x] Unsupported non-differentiable models fail clearly.

## Gate D — Release integrity

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Wheel/sdist build and pass twine.
- [x] Clean install works.
- [x] Changelog and release evidence recorded.
