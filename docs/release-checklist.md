# Release checklist — 1.3.0 (Neural Building Blocks)

## Gate A — Installability

- [x] Base wheel installs without optional packages.
- [x] Optional extras remain separate.
- [x] Wheel and sdist build.

## Gate B — Component contracts

- [x] Positional encoding shape and sequence limit.
- [x] Feed-forward shape and parameter count.
- [x] Encoder block and stack output shapes.
- [x] Mask contract documented.
- [x] `get_config`/`output_shape` available.

## Gate C — Correctness

- [x] Exact positional values tested.
- [x] Causal mask invariance tested.
- [x] Input and parameter gradients finite.
- [x] Stacked encoder parameter discovery tested.
- [x] Invalid head count tested.

## Gate D — Scope honesty

- [x] No claim of complete transformer/language-model support.
- [x] Recurrent layers and decoder/cross-attention documented as deferred.
- [x] Example executes.

## Gate E — Release integrity

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Changelog and release evidence recorded.
- [x] API inventory and docs updated.
