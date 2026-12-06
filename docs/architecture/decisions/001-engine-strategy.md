# ADR 001 — Engine strategy

## Status

Accepted.

## Context

The workbench adapts ideas from FROM ZERO / AI Maths Labs, which contains a
pure-Python tensor engine. The workbench itself promised NumPy-backed numerical
operations.

Maintaining two engines creates divergence in broadcasting, reduction and dtype
behaviour, and doubles the surface that must be tested.

## Decision

The workbench ships **one** engine: the NumPy-backed implementation in
`research_workbench.neural_networks`.

The pure-Python FROM ZERO engine is **not** vendored into this repository. Its
design patterns (explicit graph, topological backward pass, optimiser equations)
inform the implementation and are credited in `ATTRIBUTION.md`.

If a zero-dependency educational engine becomes a requirement, it will be added
as a separate optional package with its own contract and parity tests — never
silently substituted for the NumPy engine.

## Consequences

- Broadcasting and dtype behaviour are NumPy semantics and are tested as such.
- Documentation must not describe the NumPy engine as zero-dependency.
- A future pure-Python engine requires an explicit ADR superseding this one.
