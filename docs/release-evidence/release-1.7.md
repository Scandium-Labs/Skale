# Release evidence — 1.7.0

Date: 2026-12-06  
Branch: `hardening/1.7-reliability`  
Baseline: `a524a8d` (1.6.0, 357 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **384 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile / secret scan | clean |
| Wheel + sdist | built |
| `twine check` | both PASSED |
| Clean venv install | version 1.7.0 |
| Optional packages absent | Streamlit, Matplotlib, Plotly, Torch, sklearn |

## Reliability changes

- Correctness matrix committed.
- Property tests for broadcasting, batched matmul, reductions, `stack`/`getitem`
  and `no_grad`.
- Stability suite for extreme softmax/log-sum-exp, conditioning, zero variance,
  constant targets, single-class evaluation, masks and long sequences.
- Reproducibility/leakage suite for seeds, generators, model initialisation,
  split manifests, train-only scaling, benchmarks and k-means.
- Stable-signature contract tests.

## Fixed defects

1. `Pipeline.fit` passed `Dataset` objects to scalers expecting arrays; it now
   fits on training features and transforms without refitting.
2. Fully masked attention queries returned NaNs; now they raise a clear error.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/unit/test_pipeline.py` | 4 |
| `tests/numerical/test_stability_suite.py` | 9 |
| `tests/numerical/test_autograd_properties.py` | 5 |
| `tests/unit/test_reproducibility_contracts.py` | 8 |
| `tests/public_api/test_stable_signatures.py` | 1 |
| **Total suite** | **384** |

## Known limitations

- No bitwise cross-hardware guarantee.
- Non-smooth operations test documented conventions.
- Conv/recurrent layers remain reference implementations.
- Adversarial robustness and SHAP attribution remain deferred.

## Build and clean-install evidence

```text
dist/ai_research_workbench-1.7.0-py3-none-any.whl   204 KB
dist/ai_research_workbench-1.7.0.tar.gz             151 KB

version: 1.7.0
twine check: wheel PASSED, sdist PASSED
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
```
