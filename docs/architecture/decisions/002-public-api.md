# ADR 002 — Public API stability

## Status

Accepted.

## Decision

The following are supported public interfaces and follow semantic versioning:

- `research_workbench.math_engine` exported names.
- `research_workbench.data` exported names.
- `research_workbench.models` estimators and `Sequential`.
- `research_workbench.neural_networks` exported `Tensor`, `Parameter`, modules,
  layers, activations, losses, initialisers and optimisers.
- `research_workbench.training` trainer, history, callbacks, checkpoints.
- `research_workbench.evaluation` metric functions.
- `research_workbench.diagnostics` `ModelDiagnostics`, `diagnose`, result types,
  `Rule` and thresholds.
- `research_workbench.experiments` experiment, tracker, registry, artifacts.
- `research_workbench.assistant` assistant, provider interface, context builders.
- `research_workbench.reporting` report builder.
- `research_workbench.cli` commands.

Anything not exported from a package `__init__` or documented in
`docs/api.md` is internal and may change without notice.

## Rules

1. Adding optional keyword arguments is backwards compatible.
2. Renaming or removing an exported name requires a minor/major version bump
   and a changelog entry.
3. Metrics and optimiser defaults are part of the contract: changing a default
   requires a changelog note and a comparison test.
4. Deprecations remain functional for at least one minor release.
