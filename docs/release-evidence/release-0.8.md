# Release evidence — 0.8.0

Date: 2026-12-06  
Branch: `feat/research-lab-dashboard`  
Baseline: `4482773` (0.7.0, 287 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **296 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile | clean |
| Secret scan | clean |
| Performance script | executes |
| Wheel + sdist | built |
| Clean venv install | breadth models/layers run without optional packages |

## Performance change

Before: assignment allocated `(n_samples, n_clusters, n_features)`.

After: `‖x−c‖² = ‖x‖² + ‖c‖² − 2x·c`, using an `(n_samples, n_clusters)` matrix.

Local smoke measurement (2000 samples, 10 features, 5 clusters, 3 restarts):
approximately 10–20 ms for `KMeans.fit` on the development machine. This is not
a CI threshold and is not comparable across machines.

Equivalence with brute-force pairwise squared distances is tested to `1e-10`.

## Compatibility coverage

- Legacy experiment payload without new fields loads with defaults.
- Legacy event JSON without `schema_version` loads as version 1.
- `optimization` alias and legacy import paths work.
- Supported extras are `visualization`, `dashboard`, `reference`, `dev`, `all`.
- Removed `ui`/`app` extras are not silently reintroduced.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/public_api/test_compatibility.py` | 8 |
| k-means equivalence | 1 |
| **Total suite** | **296** |

## Known limitations

- Conv2D/MaxPool2D remain Python loops.
- Timing smoke numbers are machine-dependent; no CI performance gates.
- No automatic migration of unknown future schemas; they fail explicitly.

## Build and clean-install evidence

```text
dist/ai_research_workbench-0.8.0-py3-none-any.whl   177 KB
dist/ai_research_workbench-0.8.0.tar.gz             131 KB

version: 0.8.0
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
kmeans inertia: 568.3
convolution: (1, 2, 4, 4)
attention: (1, 2, 4)
```
