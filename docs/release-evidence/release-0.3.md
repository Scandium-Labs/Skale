# Release evidence — 0.3.0

Date: 2026-12-06  
Branch: `feat/research-lab-dashboard`  
Baseline: `1547c7a` (0.2.0, 233 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **244 passed** |
| `ruff check .` | clean |
| `ruff format --check src tests examples scripts app` | clean |
| `python -m compileall -q src app` | clean |
| Secret scan | clean |
| `python examples/quickstart.py` | completed |
| `python -m build` | sdist + wheel |
| Clean venv + wheel install | import + training + gradient check OK |
| Optional packages in clean venv | Streamlit/Matplotlib/Plotly/Torch/sklearn absent |
| `metadata Requires-Dist` core set | NumPy, SciPy, Pandas, Typer |

## Clean-install evidence

```text
/tmp/rw-clean  (venv without system site packages)
pip install dist/ai_research_workbench-0.3.0-py3-none-any.whl
version: 0.3.0
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
training loss: 0.6419 status: completed
gradient check: [6.0]
```

The core package trains a model and computes gradients with no optional
visualisation, dashboard, reference or AI packages installed.

## Public API work

- `docs/api/public_api.md` inventories stable, experimental, internal and
  compatibility surfaces.
- `tests/public_api/test_import_contract.py`:
  - imports the core with optional packages blocked;
  - asserts Matplotlib/Plotly/Streamlit are not imported by core import;
  - verifies actionable optional-dependency errors;
  - checks documented modules import;
  - checks distribution metadata contains no optional core dependencies;
  - checks runtime version matches installed metadata.

## Python-first workflow

`examples/quickstart.py` and `docs/quickstart.md` demonstrate:

data → stratified splits → scaler → MLP → event stream → bounded snapshots →
evaluation → diagnostics → experiment record → HTML/Markdown report.

It runs without Streamlit or plotting libraries.

## Schema versions

| Record | Field |
| --- | --- |
| Experiment | `schema_version: 1` |
| Training event | `schema_version: 1` |
| Snapshot metadata | `schema_version: 1` |
| Diagnostics report | `schema_version: 1` |
| Benchmark result | `schema_version: 1` |

Unsupported versions raise a clear error. Older records without the field load as
version 1 where the schema is additive.

## Test distribution

| Area | Tests |
| --- | ---: |
| Math | 27 |
| Data | 11 |
| Models | 8 |
| Tensor/autograd | 23 |
| Numerical/optimisers/reference | 28 |
| Training | 15 |
| Evaluation | 8 |
| Diagnostics | 13 |
| Experiments | 9 |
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
| **Total** | **244** |

## Known limitations carried forward

- `EvaluationResult` is not yet a typed public result; metrics return floats and
  dictionaries. Planned for 0.4.0.
- Benchmark reports still lack embedded statistical tests. Planned for 0.5.0.
- The dashboard is single-user with no cancellation or job queue.
- The Streamlit launcher is repository-only and is not shipped in the wheel.
- Diagnostics remain heuristics with configurable thresholds.
