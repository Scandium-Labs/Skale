# Release evidence — 1.8.0

Date: 2026-12-06  
Branch: `hardening/1.7-reliability`  
Baseline: `5ffaa89` (1.7.0, 384 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **390 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile / secret scan | clean |
| Wheel + sdist | built |
| `twine check` | both PASSED |
| Clean venv install | version 1.8.0 |
| Optional packages absent | Streamlit, Matplotlib, Plotly, Torch, sklearn |

## Integrated Gradients

- Straight-line path with midpoint Riemann approximation.
- Configurable baseline, target output and steps.
- Batch attribution output with per-sample completeness error.
- Exact closed-form attribution on a linear model.
- Deterministic results.
- Model parameters, existing gradients and training mode restored.
- Clear errors for invalid steps/baseline/target and non-Tensor models.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/unit/test_integrated_gradients.py` | 6 |
| **Total suite** | **390** |

## Known limitations

- Attribution is baseline-relative and not causal.
- Only differentiable workbench Tensor models are supported.
- SHAP adapter remains future work.
- Attention-based explanation is not treated as attribution.

## Build and clean-install evidence

```text
dist/ai_research_workbench-1.8.0-py3-none-any.whl   206 KB
dist/ai_research_workbench-1.8.0.tar.gz             152 KB

version: 1.8.0
twine check: wheel PASSED, sdist PASSED
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
```
