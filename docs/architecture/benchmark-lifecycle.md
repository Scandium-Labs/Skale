# Benchmark lifecycle

This note maps the existing benchmarking components and the 1.13.0 protocol
layer. The protocol layer extends the current runner; it does not replace it.

## Existing components

| Component | Location | Role |
| --- | --- | --- |
| `Benchmark` | `benchmarking/runner.py` | Fixed-split comparison across models and seeds |
| `BenchmarkResults` | `benchmarking/runner.py` | Aggregated mean/std/min/max and timing |
| `compare_models` | `benchmarking/statistics.py` | Paired statistics and Holm correction |
| `render_markdown` / `render_html` | `benchmarking/reports.py` | Comparison reports |
| `EvaluationResult` / `MetricRecord` | `evaluation/results.py` | Typed metric semantics |
| `Experiment` / `ExperimentRegistry` | `experiments/` | Manifest, artifacts, provenance |
| `BenchmarkSuite` / `run_suite` | `benchmarking/suite.py` | **New:** versioned protocols, cases and per-case evidence |

## Lifecycle

```text
BenchmarkProtocol  (how cases are scored and repeated)
        |
BenchmarkSuite     (versioned cases + dataset provenance)
        |
run_suite          (validate, execute, capture, aggregate)
        |
SuiteRun           (per-case results + aggregate + provenance)
        |
save / load_run    (data-only artifacts with checksums)
        |
report             (observed results, coverage, limitations)
```

## Boundaries

- `Benchmark` remains the tool for "compare these models on one split".
- The protocol layer answers "what exactly was evaluated, case by case".
- Model adapters live in `adapters/` (1.0.0). `run_suite` still accepts a plain
  model, callable or any object exposing `run_case`/`predict`, and now checks
  `protocol.required_capabilities` when an adapter is supplied.
- Benchmark packs are a 1.15.0 concern. No domain pack ships in 1.13.0.
- Statistical comparison across runs remains in `benchmarking/statistics.py` and
  is developed further in 1.16.0.

## Non-goals

- No universal benchmark score.
- No benchmark leaderboard or hosted service.
- No automatic download of datasets.
- No model execution in the core import path.
