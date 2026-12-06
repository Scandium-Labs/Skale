# Training observability

Visualisation, diagnostics and assistant context should consume recorded evidence,
not reach into trainer internals. Two mechanisms provide that evidence:

1. an ordered **event stream** for the run lifecycle;
2. a bounded **snapshot store** for selected internal tensors.

Both are opt-in or size-bounded; neither is required to train a model.

## Event stream

```python
from research_workbench.training import EventStream, Trainer

stream = EventStream()
trainer = Trainer(model, optimizer, loss, event_stream=stream)
history = trainer.fit(X, y, epochs=5)

for event in stream:
    print(event.sequence, event.event_type, event.epoch, event.payload)

stream.save_jsonl("outputs/run/events.jsonl")
```

Event types:

| Event | Emitted when | Typical payload |
| --- | --- | --- |
| `run_started` | after validation, before epoch 1 | samples, features, epochs, batch size, parameter count, policy |
| `epoch_started` | start of each epoch | number of batches |
| `batch_completed` | optional, per batch | loss, batch size |
| `validation_completed` | after validation evaluation | validation loss and metrics |
| `epoch_completed` | after metrics and snapshots | train/val loss, LR, gradient/parameter norms, duration, metrics |
| `run_completed` | successful finish | epochs completed, best validation loss |
| `run_stopped` | early stopping | same as completed |
| `run_failed` | exception | error type and message |
| `checkpoint_saved` | reserved for explicit checkpointing | path, checksum |

The stream is ordered by a monotonically increasing `sequence`, bounded by
`max_events`, and serialisable to JSON Lines. Events never contain model tensors.

A listener can drive live dashboards:

```python
stream.subscribe(lambda event: print(event.event_type))
```

## Recording policy

```python
from research_workbench.training import RecordingPolicy

policy = RecordingPolicy(
    weights="every_epoch",          # "off" | "every_epoch" | "every_n_epochs"
    gradients="every_n_epochs",
    activations="every_epoch",
    every_n_epochs=5,
    activation_layers=[1],          # None means every layer
    activation_sample_size=32,
    max_snapshot_bytes=50_000_000,
    batch_events=False,
)
trainer = Trainer(model, optimizer, loss, recording_policy=policy)
```

- Defaults are all `"off"`; instrumentation is never silently expensive.
- Activation capture runs a forward pass on a small sample in **evaluation
  mode**, so dropout is disabled and batch-norm running statistics are not
  updated.
- The store prunes oldest snapshots when the byte budget is exceeded and counts
  skipped oversized snapshots.

## Snapshot schema

Each snapshot records:

- `kind` (`weights`, `gradients`, `activations`);
- `name` (parameter or layer identifier);
- `epoch` and optional `step`;
- shape and dtype;
- values;
- SHA-256 checksum over shape, dtype and bytes.

`SnapshotStore.save(directory)` writes one compressed `.npz` per snapshot plus
`snapshots.json` with metadata, checksums and paths. SQLite is not used for raw
arrays.

## Read-only rendering

Visualisations render from `History` and `Snapshot` values. A regression test:

1. trains with activation and weight capture;
2. copies model parameters;
3. renders training curves, activation histograms and a decision boundary;
4. asserts every parameter is byte-identical afterwards.

The activation capture path is also tested against batch-normalisation running
statistics.

## What is not recorded

- Full optimiser state in snapshots (checkpoints handle that).
- Every batch's activations by default.
- Raw datasets inside records (only hashes and references).
