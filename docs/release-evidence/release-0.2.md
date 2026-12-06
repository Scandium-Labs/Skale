# Release evidence — 0.2.0

Date: 2026-12-06  
Branch: `feat/research-lab-dashboard`  
Baseline: `ebac37f` (0.1.0, 144 tests)

## Verification

| Check | Result |
| --- | --- |
| `python -m pytest` | **233 passed** |
| `ruff check .` | clean |
| `ruff format --check src tests examples scripts app` | clean |
| `python -m compileall -q src app` | clean |
| `python scripts/scan_secrets.py` | clean |
| `python scripts/verify_installation.py` | installation OK |
| `rw demo` | completed, offline |
| `python -m build` | sdist + wheel built |
| Wheel import | `research_workbench 0.2.0` |
| Wheel gradient check | `x²` derivative = 4 at x = 2 |
| AppTest | 7 pages load, 3 interactions, full training run |

## Build artifacts

```text
dist/ai_research_workbench-0.2.0-py3-none-any.whl   152 KB
dist/ai_research_workbench-0.2.0.tar.gz             113 KB
```

The wheel contains the library and CLI only. The Streamlit launcher is run from
the repository, as documented in `docs/dashboard.md`.

## Environment

- Python 3.13.9
- NumPy 2.5.3
- SciPy 1.18.1
- Pandas 2.3.3
- Matplotlib 3.10.6
- Plotly 6.3.0
- scikit-learn 1.7.2
- Streamlit 1.51.0 (UI tests only)
- PyTorch 2.6.0+cu124 (optional reference only)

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
| Experiments | 8 |
| Benchmarking | 5 |
| Assistant | 13 |
| Visualisation | 11 |
| CLI | 5 |
| Shape policy | 23 |
| Properties | 5 |
| Facade | 6 |
| Integration | 2 |
| AppTest | 10 |
| Events/recording | 12 |
| **Total** | **233** |

## Known limitations

- Small-scale, synthetic demonstrations only.
- Diagnostics are heuristics; thresholds need calibration.
- No significance testing in benchmark reports.
- Dashboard is single-user, with no cancellation or job queue.
- The Streamlit pages are not packaged in the wheel.
