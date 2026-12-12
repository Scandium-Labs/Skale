# Compatibility and migration

The workbench follows semantic versioning. Current `skale.ai` 1.x releases keep
stable APIs backward compatible within the 1.x line; behaviour changes are
documented here and in `CHANGELOG.md`.

> **Pre-rename history.** Versions 1.10–1.13 in this page belong to the earlier
> `research_workbench` / `ai-research-workbench` lineage. They predate the
> `skale.ai` distribution and are not PyPI releases of `skale.ai`. Current
> `skale.ai` releases are 1.0.x and 1.1.x.

## Supported surface

- Python 3.11, 3.12, 3.13, 3.14. Python 3.15 is a preview.
- Core dependencies: NumPy, SciPy, Pandas, Typer.
- Optional extras: `visualization`, `dashboard`, `reference`, `dev`, `all`.
- Public API inventory: [api/public_api.md](api/public_api.md).

## Migration notes

### 0.2 → 0.3

| Change | Action |
| --- | --- |
| Core no longer requires Matplotlib, Plotly, Streamlit | install `[visualization]` / `[dashboard]` when needed |
| `ui` extra renamed | use `[dashboard]` |
| `app` extra removed | use `[dashboard]` |
| Pydantic removed | no action; it was unused |
| Optional visualisation missing | actionable `ImportError` naming the extra |

### 0.3 → 0.4

| Change | Action |
| --- | --- |
| Typed `EvaluationResult` introduced | prefer it over bare metric dicts; metric functions still work |
| Experiment fields added | old payloads load with defaults (`schema_version=1`) |
| Registry schema versioned | version 1 supported; future versions raise |
| Diagnostic results gained `code`/`limitations` | old fields still present |

### 0.4 → 0.5

| Change | Action |
| --- | --- |
| Benchmark reports may include statistics | pass `baseline_model=` to `report()` |
| Timing uses median/p95 in text | parse `timing_summary()` for structured values |
| Protocol records hashes/environment | no action |

### 0.5 → 0.7

| Change | Action |
| --- | --- |
| New estimators and layers | additive |
| `.score()` fixed for classical models | code relying on the old exception must be updated |
| Conv2D/attention experimental performance | small inputs; loops by design |

### 0.7 → 0.8

| Change | Action |
| --- | --- |
| K-means uses the norm identity | numerical results should match brute force within tolerance |
| Compatibility tests added | no action |
| Performance script added | optional |

## Deprecation policy

1. Prefer additive changes.
2. A deprecated public name remains functional for at least one minor release.
3. Deprecations are announced in the changelog and docstring.
4. Removed extras or import paths are listed in the migration table.
5. Internal modules can change without notice; use the public inventory.

## Legacy import paths kept for compatibility

```python
from skale.math_engine.optimization import gradient_descent  # US spelling alias
from skale.models import Sequential
from skale.neural_networks.parameter import Parameter
from skale.training.early_stopping import EarlyStopping
```

## Reproducibility compatibility

- Older experiment records missing new fields load with defaults.
- Older event JSON without `schema_version` loads as version 1.
- Unsupported experiment/event/snapshot schemas fail explicitly.
- Checkpoints are `.npz` + JSON metadata; no arbitrary pickle execution.

## 1.0.0 migration

| Change | Action |
| --- | --- |
| Distribution renamed to `skale.ai` | install with `pip install skale.ai` |
| Primary import namespace is `skale` | prefer `import skale` |
| `research_workbench` namespace retained | existing 1.x imports keep working |
| Primary CLI is `skale` | `rw` remains as an alias |
| Capability-aware model adapters added | optional; `run_suite` still accepts plain models |
| Benchmark protocols require versioned metadata | see `docs/benchmarks/` |

No experiment, event, snapshot, `.rwmodel` or `.rwcheckpoint` schema changed in
1.0.

## Pre-rename 1.x lineage (historical)

- The 1.x line used `ai-research-workbench`, `research_workbench` and `rw`.
- These names remain available as compatibility shims in 2.x.
- Minor releases are additive for stable APIs.
- Experimental APIs may change in a minor release.
- Deprecated public APIs remain functional for at least one minor release and are
  listed in the changelog.
- Result and archive schemas are versioned; unsupported versions fail explicitly.
- Behaviour changes that alter metrics, splits or defaults are documented even if
  the signature is unchanged.

### 1.10 → 1.11

| Change | Action |
| --- | --- |
| `.rwmodel` archives added | use `research_workbench.serialization` for inference |
| `.rwcheckpoint` checkpoints added | use the serialization API for resume state |
| Legacy `.npz` training checkpoints | still supported; prefer the versioned API |

### 1.11 → 1.12

| Change | Action |
| --- | --- |
| Installation docs corrected to `ai-research-workbench` | use the real distribution name |
| External-install verifier added | optional; requires network for dependencies |
| Extension guides and tests added | no API change |
