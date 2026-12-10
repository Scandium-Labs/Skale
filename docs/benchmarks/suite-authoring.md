# Authoring a benchmark suite

A `BenchmarkSuite` binds one protocol to a versioned set of cases and records
dataset provenance.

## Structure

```python
from research_workbench.benchmarking import BenchmarkCase, BenchmarkSuite

suite = BenchmarkSuite(
    id="moons-reliability",
    version="1.0.0",
    description="Per-case label agreement on a synthetic split.",
    task="binary_classification",
    protocol=protocol,
    cases=(
        BenchmarkCase(id="case-000", inputs=X[0:1], target=y[0:1], tags=("moons",)),
        BenchmarkCase(id="case-001", inputs=X[1:2], target=y[1:2], tags=("moons",)),
    ),
    dataset_id="make_moons",
    dataset_version="1.0.0",
    dataset_hash="<sha256>",
    license="synthetic",
    limitations=("Small sample.",),
    metadata={"generator": "make_moons", "noise": 0.2},
)
```

## Case contract

| Field | Meaning |
| --- | --- |
| `id` | Stable, unique within the suite |
| `inputs` | Passed to the model or adapter |
| `target` | Available to the scorer |
| `metadata` | JSON-compatible annotations |
| `tags` | Grouping labels |
| `weight` | Positive relative weight (recorded; aggregation in 1.13.0 is unweighted) |
| `excluded` | Skip execution |
| `exclusion_reason` | Required when excluded |

Case ids must be stable across suite versions. Renaming a case breaks comparison
with earlier runs.

## Validation

Construction rejects duplicate case ids, malformed versions, a suite/protocol
task mismatch, and a suite with no executable cases. Dataset hashes without a
dataset id are rejected.

## Exclusions

Exclusions are visible evidence, not silent filtering:

```python
BenchmarkCase(
    id="ambiguous",
    inputs=X[2:3],
    target=y[2:3],
    excluded=True,
    exclusion_reason="label disputed by two annotators",
)
```

Excluded cases are counted in coverage and never passed to the model.

## Dataset provenance

Record at least:

- `dataset_id`;
- `dataset_version` or immutable revision;
- `dataset_hash` over the evaluated split;
- `license` or reuse terms.

Do not bundle restricted datasets in the package. Load them through a documented
local path or an explicit download step outside the core library.

## Versioning

Bump `suite.version` when cases, targets, exclusions or dataset content change.
Bump the protocol version when scoring or repetition semantics change. A run is
only comparable to another run when both suite and protocol identities match.
