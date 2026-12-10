# Result schema

`run_suite` returns a `SuiteRun`. `SuiteRun.to_dict()` is the canonical JSON
record; `save()` writes it as a small, checksummed directory.

## Run directory

```text
run/
    manifest.json     run metadata, suite, model, aggregate, limitations
    cases.jsonl       one JSON object per case execution
    checksums.json    SHA-256 of manifest.json and cases.jsonl
```

## `manifest.json`

| Field | Meaning |
| --- | --- |
| `schema_version` | Run schema (currently `1`) |
| `run_id` | Unique run identifier |
| `suite` | Full suite definition, including protocol and cases |
| `suite_id`, `suite_version`, `suite_hash` | Suite identity and hash |
| `protocol_hash` | Protocol identity |
| `model` | Model descriptor (type, name, version, parameters) |
| `adapter` | Adapter identifier |
| `adapter_info` | Adapter identity, version and model-specific capabilities |
| `random_state` | Base seed |
| `repetitions` | Executions per case |
| `package_version` | SKALE version |
| `environment` | Python, platform, NumPy and SciPy versions |
| `aggregate` | Metric summaries and `_coverage` |
| `timing` | Total and mean per-case duration |
| `limitations` | Suite and protocol limitations |
| `case_results_file` | Always `cases.jsonl` |

`aggregate` contains one entry per metric:

```json
{
  "exact_match": {
    "mean": 0.83,
    "std": 0.38,
    "min": 0.0,
    "max": 1.0,
    "n": 60,
    "direction": "higher"
  },
  "_coverage": {"executions": 60, "successful": 60, "failed": 0, "excluded": 0}
}
```

Aggregation is over successful, non-excluded, finite per-case values across all
repetitions. Per-case and per-repetition values are preserved in `cases.jsonl`;
1.13.0 does not decompose between-case and between-repetition variance.

A `null` mean/min/max means no finite values were available.

## `cases.jsonl`

Each line records:

- `case_id` and `repetition`;
- `metrics` (may contain non-finite values represented as `null` on disk);
- `output` when capture is enabled;
- `error` as `"TypeName: message"` or `null`;
- `excluded` and `exclusion_reason`;
- `duration_ms`;
- `metadata`.

## Loading

```python
from research_workbench.benchmarking import load_run

run = load_run("outputs/moons-run")
print(run.to_markdown())
```

`load_run` verifies both checksums by default and rejects unknown schema
versions. Pass `verify_checksums=False` only for deliberate inspection of a
damaged artifact.

Checksums detect corruption. They are not signatures and do not authenticate the
run author.

## Privacy

A run manifest contains the suite definition, including each case's `inputs` and
`target`. Do not put credentials or private raw data in a suite. For sensitive
data, keep cases as references to a local, access-controlled dataset and record
only an immutable identifier or hash. Captured model outputs can also contain
sensitive text; pass `capture_output=False` to `run_suite` when outputs should
not be persisted.
