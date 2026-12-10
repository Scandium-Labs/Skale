# Benchmark protocols

A `BenchmarkProtocol` declares how a suite is evaluated. It is versioned,
hashable and validated before a run starts.

## Fields

| Field | Meaning |
| --- | --- |
| `id` | Stable identifier, for example `moons-label-accuracy` |
| `version` | Semantic version such as `1.0.0` |
| `task` | Task family, for example `binary_classification` |
| `description` | What the protocol measures |
| `metrics` | Ordered `MetricSpec` declarations |
| `repetitions` | Default number of executions per case |
| `seed` | Base random state |
| `split` | Split name recorded in evidence (`test`, `validation`, …) |
| `prompt_template_version` | Template version for generative suites |
| `timeout_seconds` | Advisory per-case timeout metadata |
| `required_capabilities` | Capabilities an adapter must provide (for example `activations`) |
| `limitations` | Known limits of the protocol |

## Metric declarations

```python
from research_workbench.benchmarking import MetricSpec

MetricSpec("exact_match", direction="higher", input_kind="label")
MetricSpec("calibration_error", direction="lower", input_kind="probability")
```

Supported directions: `higher`, `lower`.

Supported input kinds: `label`, `probability`, `continuous`, `text`,
`structured`, `unknown`.

The runner requires the scorer to return every declared metric. A missing metric
is recorded as a case error rather than silently omitted.

## Hashing and versioning

`protocol.hash` is a SHA-256 of the canonical JSON representation. It changes
when any declared field changes. Store it with every run so a score cannot be
detached from its procedure.

Bump the protocol version when you change semantics, not merely formatting. A
new case set is a suite-version change even if the protocol stays the same.

## Validation

Construction rejects:

- empty ids or descriptions;
- malformed versions;
- duplicate metric names;
- unknown directions or input kinds;
- `repetitions < 1` or a negative seed;
- non-positive timeouts.

## Timeouts

`timeout_seconds` is recorded as protocol metadata in 1.13.0. Enforcement is an
adapter concern (1.14.0), because stopping arbitrary Python or remote calls
requires a family-specific mechanism. Do not assume the runner kills a slow
model.

## Example

```python
from research_workbench.benchmarking import BenchmarkProtocol, MetricSpec

protocol = BenchmarkProtocol(
    id="binary-label-agreement",
    version="1.0.0",
    task="binary_classification",
    description="Per-case label agreement on a held-out split.",
    metrics=(MetricSpec("exact_match", direction="higher", input_kind="label"),),
    repetitions=3,
    seed=7,
    split="test",
    limitations=("Single dataset; no uncertainty estimate in 1.13.0.",),
)
print(protocol.hash)
```
