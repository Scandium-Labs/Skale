# Milestone 2 evidence — training observability

Branch: `feat/research-lab-dashboard`  
Date: 2026-12-06  
Previous commit: `b65fce6` (Milestone 1, 202 tests)

## Result

| Check | Result |
| --- | --- |
| Tests | **214 passed** |
| Ruff (`ruff check .`) | clean |
| Ruff format check | clean |
| Secret scan | clean |
| Installation smoke test | OK |

## Event stream

New `training/events.py`:

- `EventType` constants for run, epoch, batch, validation, checkpoint, completion,
  stop and failure.
- `TrainingEvent` with sequence, timestamp, run ID, epoch, step and payload.
- `EventStream` with subscriptions, bounded memory, JSONL save/load and
  `of_type()` queries.

Trainer integration:

- Every run emits `run_started` and `run_completed` / `run_stopped` /
  `run_failed`.
- Every epoch emits `epoch_started`, `validation_completed` (when validation data
  is supplied) and `epoch_completed`.
- Batch events are opt-in through `RecordingPolicy(batch_events=True)`.
- Failure events record the exception type and message before the exception is
  re-raised.

## Recording policy

New `training/recording.py`:

- `RecordingPolicy` for weights, gradients and activations, with
  `off` / `every_epoch` / `every_n_epochs` modes.
- Selected-layer activation capture, sample-size control and a byte budget.
- `Snapshot` with shape, dtype, values and SHA-256 checksum.
- `SnapshotStore` with pruning, oversized rejection, lookup and artifact export
  (`.npz` + `snapshots.json`).

Trainer integration:

- Captures weights and gradients through the existing named-parameter API.
- Captures activations in evaluation mode on a bounded probe sample.
- Adds a warning once per epoch/name when a snapshot exceeds the byte budget.

## Read-only guarantee

Two tests protect the boundary:

1. Rendering training history, activation histograms and a decision boundary
   leaves every parameter byte-identical.
2. Activation capture leaves batch-normalisation running mean/variance unchanged.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/unit/test_events_recording.py` | 12 |
| **Total suite** | **214** |

## Remaining before the UI

Milestone 3 (UI MVP) can now consume:

- `Trainer.history` for curves;
- `Trainer.event_stream` for lifecycle/status;
- `Trainer.snapshots` for selected activations/weights/gradients.

Still required before a production dashboard:

- a facade module that wraps these into stable view models;
- duplicate-run protection keyed by run ID;
- Streamlit installation and page-level AppTest coverage;
- cancellation support in the trainer.
