# Release checklist — 1.4.0 (Research Workflow and RL Foundations)

## Gate A — Installability

- [x] Base wheel installs without optional packages.
- [x] Optional extras remain separate.
- [x] Wheel and sdist build.

## Gate B — Research workflow

- [x] Cross-validation returns per-fold metrics and aggregate.
- [x] Permutation importance distinguishes signal from noise in a test.
- [x] Partial dependence shape/probability contract tested.
- [x] Noise robustness reports degradation and metadata.
- [x] Limits documented (no causality, one perturbation family).

## Gate C — RL foundations

- [x] Grid-world transitions/walls tested.
- [x] Value and policy iteration agree.
- [x] Greedy policy reaches the goal.
- [x] Q-learning and SARSA reach the goal with a seed.
- [x] Scope documented as tabular only.

## Gate D — Release integrity

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Both examples execute.
- [x] Changelog and release evidence recorded.
- [x] API inventory and docs updated.
