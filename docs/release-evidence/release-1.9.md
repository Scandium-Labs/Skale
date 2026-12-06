# Release evidence — 1.9.0

Date: 2026-12-06  
Branch: `feat/research-protocols-1.9`  
Baseline: `79f129b` (1.8.0, 390 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **400 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile / secret scan | clean |
| Wheel + sdist | built |
| `twine check` | both PASSED |
| Clean venv install | version 1.9.0 |
| Optional packages absent | Streamlit, Matplotlib, Plotly, Torch, sklearn |

## Protocols

- GroupKFold keeps groups whole; GroupShuffleSplit holds groups out.
- TimeSeriesSplit is expanding-window, chronological and supports a row gap.
- Nested CV isolates inner selection from outer estimation.
- Threshold selection is validation-only and rejects the test split.
- CalibratedClassifier fits sigmoid calibration on out-of-fold training scores.
- Metric records state label/probability/continuous inputs, averaging, positive
  label and threshold where relevant.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/unit/test_protocol_splits.py` | 4 |
| `tests/unit/test_nested_cv.py` | 5 |
| metric-semantics test | 1 |
| **Total suite** | **400** |

## Known limitations

- Group/time splitting does not solve every leakage form.
- Nested CV is in-process K-fold, not distributed or time/group aware yet.
- Calibration is sigmoid-only.
- Threshold objectives exclude cost matrices.

## Build and clean-install evidence

```text
dist/ai_research_workbench-1.9.0-py3-none-any.whl   213 KB
dist/ai_research_workbench-1.9.0.tar.gz             157 KB

version: 1.9.0
twine check: wheel PASSED, sdist PASSED
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
```
