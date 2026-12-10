# Release 1.13.0 — Benchmark protocols and suite registry

**Release date:** 2026-12-11
**Base:** 1.12.0 (`e912896`)
**Branch:** `main`

## Scope

1.13.0 adds a versioned benchmark protocol and suite lifecycle on top of the
existing `Benchmark` runner. It does not replace the runner, statistics engine,
experiment registry or reporting system, and it adds no model adapters or domain
benchmark packs.

## Interfaces

| Type | Purpose |
| --- | --- |
| `BenchmarkProtocol` | Versioned scoring/repetition procedure with a deterministic hash |
| `MetricSpec` | Metric name, direction and input kind |
| `BenchmarkCase` | One case, target, tags, weight and optional exclusion |
| `BenchmarkSuite` | Versioned cases plus dataset provenance and limitations |
| `run_suite` | Validate, execute, capture per-case results, aggregate |
| `SuiteRun` | Provenance, per-case evidence, aggregate metrics, Markdown report |
| `CaseResult` | One case execution: metrics, output, error, exclusion, duration |
| `load_run` | Load a checksummed run directory |

## Lifecycle

```text
protocol -> suite -> run_suite -> SuiteRun -> save() -> load_run() -> report
```

## Validation before execution

- protocol id/version/task and metric uniqueness;
- positive repetitions, non-negative seed, positive timeout metadata;
- suite/protocol task agreement;
- unique, stable case ids and at least one executable case;
- dataset hash/version only with a dataset id;
- declared metrics must be returned by the scorer;
- unsupported model/adapter combinations fail explicitly.

## Per-case evidence

Every execution records case id, repetition, metrics, captured output, error,
exclusion reason, duration and case metadata. Failures and exclusions are
retained rather than filtered out.

## Artifacts

`SuiteRun.save(directory)` writes:

```text
manifest.json
cases.jsonl
checksums.json
```

`load_run` verifies SHA-256 checksums and the run schema before parsing.

## Documentation

- `docs/architecture/benchmark-lifecycle.md`
- `docs/benchmarks/overview.md`
- `docs/benchmarks/benchmark-protocol.md`
- `docs/benchmarks/suite-authoring.md`
- `docs/benchmarks/result-schema.md`
- `docs/benchmarks/reproducibility.md`
- `docs/benchmarks/result-interpretation.md`
- `examples/benchmark_suite.py`

## Tests

`tests/unit/test_benchmark_suite.py` covers:

- stable protocol hashing and version sensitivity;
- duplicate case ids and task mismatch rejection;
- suite/protocol round trips;
- per-case and per-repetition execution counts;
- exclusion handling without invocation;
- captured errors and `raise_on_error`;
- missing declared metrics;
- missing targets;
- save/load round trip and Markdown stability;
- checksum tamper detection;
- unknown run schema rejection;
- report provenance and limitations;
- optional-dependency isolation of the benchmarking import.

## Recorded verification (2026-12-11)

Environment: Linux x86_64, Python 3.13.9, NumPy 2.5.3.

| Check | Result |
| --- | --- |
| `pytest` | **435 passed, 1 skipped** (opt-in external install) |
| `ruff check .` | passed |
| `ruff format --check` | 218 files formatted |
| `compileall` | passed |
| `twine check` | wheel and sdist PASSED |
| `examples/benchmark_suite.py` | exit 0; 60 executions, mean 0.8333 |
| External install workflow | suite hash `966bbdbcd7e193de`, 10 executions, no optional imports |

### Artifacts

```text
941f6e8c948f9eacce38e6da96f37edf5f2d7a8c12ab0e5bcb077a572be09ea0  ai_research_workbench-1.13.0-py3-none-any.whl
f27863f6c0af5f1c1184573b564a4d2f1df58bc1d26a8350b08f4aabf11750ae  ai_research_workbench-1.13.0.tar.gz
```

## Known limitations

- Aggregate metrics are descriptive; no confidence intervals or
  between-repetition variance decomposition.
- Aggregation is unweighted even though case weights are recorded.
- `timeout_seconds` is metadata; the runner does not cancel runaway models.
- Adapters are minimal (callable / `run_case` / `predict`); a capability registry
  is 1.14.0 work.
- No benchmark packs ship in 1.13.0.
- Comparisons across runs remain manual; compatibility checks and paired
  statistics across suites are 1.16.0 work.
