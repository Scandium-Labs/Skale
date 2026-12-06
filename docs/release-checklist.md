# Release checklist — 0.7.0 (Model Breadth)

## Gate A — Installability

- [x] Base wheel installs without optional visual/dashboard packages.
- [x] Optional extras remain separate.
- [x] Wheel and sdist build.

## Gate B — API quality

- [x] New estimators follow `fit` / `predict` / `score`.
- [x] New layers follow `Module`, `output_shape` and `get_config`.
- [x] Public API inventory updated.
- [x] `.score()` contract tested across classical estimators.

## Gate C — Numerical correctness

- [x] Convolution gradients match finite differences.
- [x] Attention Q/K/V gradients match finite differences.
- [x] Embedding scatter-add gradients tested.
- [x] Max-pool routing tested.
- [x] Causal mask verified.
- [x] Random forest reproducibility tested.

## Gate D — Research workflow

- [x] Classical breadth example executes.
- [x] Convolution/attention shapes documented.
- [x] Limitations of loop-based convolution stated.

## Gate E — Release integrity

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Changelog and release evidence recorded.
- [ ] Performance kernels (0.8.0).
- [ ] Full transformer block (later).
