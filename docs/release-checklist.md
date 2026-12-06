# Release checklist — 1.5.0 (Recurrent, Decoder, Search, Robustness)

## Gate A — Installability

- [x] Base wheel installs without optional packages.
- [x] Extras remain separate.
- [x] Wheel and sdist build.

## Gate B — Neural contracts

- [x] RNN/GRU/LSTM shapes, final-only output and initial state.
- [x] Finite recurrent gradients and a finite-difference check.
- [x] Cross-attention shapes and memory dependence.
- [x] Decoder causal mask and finite gradients.
- [x] Scope documented (Python loops, no packing).

## Gate C — Research workflow

- [x] Grid and random search use cross-validation.
- [x] SearchResult records metric/direction/best config.
- [x] Missing-value robustness reports drop.
- [x] Distribution-shift evaluation reports reference/shifted/delta.

## Gate D — Release integrity

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Examples execute.
- [x] Changelog and release evidence recorded.
- [x] API inventory and docs updated.

## Deferred

- Adversarial attacks with a formal threat model.
- Bayesian/evolutionary search and nested CV.
- Variable-length sequence packing and large-scale transformer training.
