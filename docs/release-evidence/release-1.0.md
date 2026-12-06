# Release evidence — 1.0.0

Date: 2026-12-06  
Branch: `feat/research-lab-dashboard`  
Baseline: `35255da` (0.8.0, 296 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **297 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile | clean |
| Secret scan | clean |
| Quickstart | completed |
| Wheel + sdist | built |
| Clean venv install | version 1.0.0, core training and breadth layers |
| Optional packages absent | Streamlit, Matplotlib, Plotly, Torch, sklearn |
| Runtime version == distribution metadata | yes |

## Stability declaration

- Stable: math, data, classical models, neural engine, training/events/snapshots,
  typed evaluation, diagnostics, experiments, benchmarking statistics, reporting.
- Experimental: optional assistant providers/context/proposals, some inspection
  helpers and the demo dashboard.
- Internal: tensor graph internals, SQLite details, visualisation dependency
  helpers.
- Versioning: major for breaking public/schema changes; minor for additive
  features; patch for compatible fixes.

The stable inventory is asserted by `tests/public_api/test_stability.py`.

## Core dependency contract

```text
numpy>=1.24
scipy>=1.10
pandas>=2.0
typer>=0.9
```

Extras: `visualization`, `dashboard`, `reference`, `dev`, `all`.

## Test distribution

| Area | Tests |
| --- | ---: |
| Math | 27 |
| Data | 11 |
| Models | 18 |
| Tensor/autograd | 23 |
| Numerical/optimisers/reference | 36 |
| Training | 15 |
| Evaluation | 18 |
| Diagnostics | 17 |
| Experiments | 13 |
| Benchmarking | 13 |
| Assistant | 13 |
| Visualisation | 11 |
| CLI | 5 |
| Shape policy | 23 |
| Properties | 5 |
| Facade | 6 |
| Events/recording | 14 |
| Public API/compatibility/stability | 17 |
| Integration | 2 |
| AppTest | 10 |
| **Total** | **297** |

## Known limitations

- The dashboard is single-user and not a package API.
- No safe training cancellation or job queue.
- Conv2D/MaxPool2D remain loop-based research implementations.
- No full transformer block, RNN/LSTM, SVM, boosting or RL modules.
- Diagnostics are heuristics with configurable thresholds.
- Bitwise reproducibility is not guaranteed across hardware or BLAS versions.
- Hosted deployment smoke testing is outside this library release.

## Build and clean-install evidence

```text
dist/ai_research_workbench-1.0.0-py3-none-any.whl   177 KB
dist/ai_research_workbench-1.0.0.tar.gz             131 KB

version: 1.0.0
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
quickstart: status=completed, test accuracy=0.9750, ROC AUC=0.9894
```
