# ADR 005 — Visualisation recording and read-only rendering

## Status

Accepted (recording policy partially implemented).

## Decision

Visualisations render from recorded history or snapshots. They never call
`backward()`, step an optimiser, mutate parameters, or change RNG state.

## Recording policy

Detailed capture is opt-in and bounded:

```python
RecordingPolicy(
    training_metrics="every_epoch",
    activations="selected_layers",
    gradients="every_10_steps",
    weights="every_epoch",
    parameter_snapshots="every_10_epochs",
    max_snapshot_bytes=50_000_000,
)
```

The trainer currently records loss, metric, learning-rate, gradient-norm and
parameter-norm history every epoch. Activation/weight snapshot recording with
sampling and size limits is planned for Milestone 2.

## Snapshot schema

A snapshot records:

- run ID, model ID, epoch/step;
- layer/parameter identifier;
- shape and dtype;
- compressed artifact reference or inline values;
- sampling policy identifier;
- checksum.

## Verification

A test must prove that rendering every figure for a completed run leaves model
parameters and optimiser state byte-identical. This is a Milestone 2 gate.
