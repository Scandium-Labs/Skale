# Release checklist — 0.2.0

## Core

- [x] Public imports documented (`docs/api.md`).
- [x] Numerical and gradient tests cover the supported core.
- [x] Target/prediction shape policy is explicit and tested.
- [x] Loss and optimiser edge cases are tested.
- [x] Optional integrations remain optional.

## Research workflow

- [x] A small model can be trained reproducibly.
- [x] Training history and selected internal snapshots are recorded.
- [x] Evaluation reports identify split and metric definitions.
- [x] Diagnostics provide evidence, causes and limitations.
- [x] Experiment records can be compared and exported.

## Visual lab

- [x] 2-D function/derivative exploration works.
- [x] 3-D objective surfaces work.
- [x] Optimiser animation uses recorded traces.
- [x] Architecture and layer statistics are inspectable.
- [x] Rendering is read-only.

## User interface

- [x] The main offline workflow works end to end.
- [x] Every page has an AppTest smoke test.
- [x] Training starts only on an explicit click.
- [x] Errors and limitations are understandable.
- [x] AI-disabled mode is the default.

## Assistant

- [x] Core product works without AI.
- [x] Assistant uses recorded context only.
- [x] Numeric claims are traceable to run data.
- [x] Proposals validate against a schema and require approval.
- [x] Proposal review cannot execute or mutate an experiment.

## Release

- [x] Fresh editable install passes.
- [x] Full test suite and lint pass.
- [x] Sdist and wheel build.
- [x] Wheel imports and runs a gradient check.
- [x] Documentation matches actual behaviour.
- [x] No secrets are tracked.
- [x] Offline demo works.
- [ ] Hosted deployment smoke test (out of scope for local release).
- [ ] Safe training cancellation (documented limitation).
