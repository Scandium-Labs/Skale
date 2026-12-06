# Release evidence — 1.6.0

Date: 2026-12-06  
Branch: `feat/assistant-context-api`  
Baseline: `971860e` (1.5.0, 353 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **357 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile / secret scan | clean |
| Wheel + sdist | built |
| Clean venv install | version 1.6.0 |
| Optional packages absent | Streamlit, Matplotlib, Plotly, Torch, sklearn |

## Model cards

- Markdown rendered from recorded experiment evidence only.
- Includes identity, versions, seed, data hash, configuration, metrics,
  diagnostics, artifacts, limitations and reproducibility notes.
- Typed evaluation values can be included with split-prefixed names.
- Missing evidence is stated as missing.

## Split comparison

`compare_split_manifests` reports differences in:
- dataset hash;
- sample count;
- class counts;
- seed values.

Incompatible split manifests are flagged for reporting.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/unit/test_model_card.py` | 4 |
| **Total suite** | **357** |

## Known limitations

- Model cards do not establish fairness, safety or generalisation.
- Rendering does not recalculate metrics.
- Split comparison covers recorded manifests only.

## Build and clean-install evidence

```text
dist/ai_research_workbench-1.6.0-py3-none-any.whl   204 KB
dist/ai_research_workbench-1.6.0.tar.gz             150 KB

version: 1.6.0
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
twine check: wheel PASSED, sdist PASSED
```
