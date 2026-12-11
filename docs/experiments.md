# Experiments, manifests and artifacts

An experiment records a model, its configuration and its results in a form you can compare later.

## Lifecycle

```text
running → completed
        → stopped   (early stopping)
        → failed    (exception recorded)
```

`Experiment` rejects unknown statuses. The trainer's `status` and the experiment
record should agree when a run completes.

## Manifest

`Experiment.to_manifest()` produces a storage-independent structure:

```python
{
  "schema_version": 1,
  "experiment_id": "exp_...",
  "name": "quickstart_moons_mlp",
  "created_at": "2026-12-06T...",
  "status": "completed",
  "parent_experiment_id": None,
  "code": {"package_version": "0.4.0", "git_commit": "..."},
  "environment": {"python": "...", "numpy": "...", "platform": "..."},
  "data": {
    "dataset_name": "moons(noise=0.2)",
    "dataset_hash": "...",
    "split_manifest": {"seed": 42, "splits": {...}}
  },
  "model": {"summary": "Model: Sequential ..."},
  "training": {"seed": 42, "config": {...}},
  "evaluation": {"metrics": {...}, "results": [EvaluationResult...]},
  "diagnostics": {...},
  "artifacts": [{"path": "...", "checksum": "..."}],
  "notes": [...]
}
```

## Split manifests

```python
from skale.experiments import split_manifest

manifest = split_manifest(
    {
        "train": (X_train, y_train),
        "validation": (X_val, y_val),
        "test": (X_test, y_test),
    },
    seed=42,
)
```

Each split records sample count, feature count, a content hash, and class counts
when the target has at most 20 distinct values. Continuous targets record
min/max instead of enumerating values.

Hash identity is about arrays, not provenance: two identical arrays with
different sources hash the same.

## Artifacts

```python
from skale.experiments import save_artifact, verify_artifact

artifact = save_artifact("outputs/history.npy", history_array)
experiment.record_artifact(artifact)
assert verify_artifact(artifact)
```

`verify_artifact` re-hashes the file. A modified or missing artifact returns
`False`. Large arrays live on disk; SQLite stores metadata and references, not
tensor blobs.

## Registry schema

The SQLite registry records `schema_version` in `schema_info`. The library
supports version 1. Opening a future version raises an explicit error instead of
silently misreading columns.

## Reproducibility distinctions

Recorded: seed, config, dataset hash, split manifest, package version, Python and
dependency versions, platform, git commit when available, metrics, diagnostics
and artifact checksums.

Not guaranteed: bitwise reproducibility across BLAS versions, thread counts, GPU
kernels or different hardware. A seed makes runs comparable, not identical.

## Safe loading

- Checkpoints are `.npz` arrays plus JSON metadata; loading does not execute
  arbitrary pickle code.
- Unsupported checkpoint or manifest versions should fail clearly.
- Verification is explicit: call `verify_artifact` before treating a file as the
  artifact a report references.
