# Release evidence — 0.4.0

Date: 2026-12-06  
Branch: `feat/research-lab-dashboard`  
Baseline: `a314146` (0.3.0, 244 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **262 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| `python -m compileall -q src app` | clean |
| Secret scan | clean |
| `python examples/quickstart.py` | completed |
| `python -m build` | wheel + sdist |
| Clean venv install | 0.4.0 import + training + manifest + gradient check |
| Optional packages absent in clean venv | Streamlit, Matplotlib, Plotly, Torch, sklearn |

## Typed evaluation

- `EvaluationResult` and `MetricRecord` are exported from
  `research_workbench.evaluation`.
- `ClassificationEvaluator`, `RegressionEvaluator`, `ClusteringEvaluator`.
- Metrics carry split, task, direction and sample count.
- Mixed-split results raise `ValueError`.
- Unstable cases emit warnings (single class, no probability scores, zero
  targets, fewer than two clusters).

## Experiment lifecycle

- `Experiment.to_manifest()` covers code, environment, data, training,
  evaluation, diagnostics, artifacts and notes.
- `split_manifest()` records size, feature count, hash and class counts.
- `record_evaluation()` validates and attaches `EvaluationResult`.
- `record_artifact()` requires path and checksum.
- `verify_artifact()` re-hashes files.
- SQLite registry records `schema_version` and rejects future versions.
- Unknown experiment statuses are rejected.

## Diagnostics

- Findings carry `code`, `limitations` and `schema_version: 1`.
- `DiagnosticAnalysis.to_dict()` includes the active thresholds.
- Row-overlap leakage is high severity; a validation-loss gap alone is medium.
- Short histories produce no findings rather than guesses.

## Correctness fix

Model outputs are logits. The CLI demo, facade, quickstart, neural-network
example, installation smoke test and training tests now apply `stable_sigmoid`
before thresholding or probability metrics. Typed evaluation surfaced the issue
because probabilities outside `[0, 1]` are rejected.

## Test distribution

| Area | Tests |
| --- | ---: |
| Math | 27 |
| Data | 11 |
| Models | 8 |
| Tensor/autograd | 23 |
| Numerical/optimisers/reference | 28 |
| Training | 15 |
| Evaluation | 18 |
| Diagnostics | 17 |
| Experiments | 13 |
| Benchmarking | 5 |
| Assistant | 13 |
| Visualisation | 11 |
| CLI | 5 |
| Shape policy | 23 |
| Properties | 5 |
| Facade | 6 |
| Events/recording | 14 |
| Public API | 8 |
| Integration | 2 |
| AppTest | 10 |
| **Total** | **262** |

## Known limitations

- Benchmark reports still lack embedded significance tests (0.5.0).
- Assistant read-only context is not yet a full tool API (0.6.0).
- Dashboard is single-user with no cancellation or job queue.
- Diagnostics remain heuristics with configurable thresholds.
- Typed evaluation is Python/API-level; the dashboard still displays a subset.


## Build artifacts

```text
dist/ai_research_workbench-0.4.0-py3-none-any.whl   161 KB
dist/ai_research_workbench-0.4.0.tar.gz             120 KB
```

Clean environment check:

```text
version: 0.4.0
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
training: 0.64 completed
split manifest: 80
manifest sections: artifacts, code, created_at, data, description,
diagnostics, environment, evaluation, experiment_id, model, name, notes,
parent_experiment_id, schema_version, status, training
```
