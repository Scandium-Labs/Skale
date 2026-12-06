# Baseline — 1.6.0 (2026-12-06)

| Field | Value |
| --- | --- |
| Repository | `/home/shamique/projects/ai-research-workbench` |
| Commit | `ee455a573e2f19f13ad561df8399894221bea365` |
| Branch before work | `feat/assistant-context-api` |
| New branch | `hardening/1.7-reliability` |
| Working tree | clean |
| Version | 1.6.0 |
| Tests | **357 passed** |
| Ruff / format | clean |
| Wheel | `ai_research_workbench-1.6.0-py3-none-any.whl` |
| Sdist | `ai_research_workbench-1.6.0.tar.gz` |
| Twine check | both PASSED |

## Artifact checksums

```text
0af64d72f109cb8a14919e7f713ec557a04a6a7f312c2b52d9d8d8fe5570d225  ai_research_workbench-1.6.0-py3-none-any.whl
06a2796d39070cb1cdfc777cbc94a94d9746d1bea52c960f1a0a5a0a17bf7d77  ai_research_workbench-1.6.0.tar.gz
```

## Environment

- Python 3.13.9
- Linux 7.0.0-42-generic x86_64
- NumPy 2.5.3, SciPy 1.18.1, Pandas 2.3.3, Matplotlib 3.10.6, Plotly 6.3.0
- scikit-learn 1.7.2, PyTorch 2.6.0+cu124 (optional reference)
- Streamlit 1.51.0 (dashboard tests only)

## Core metadata

`Requires-Dist`: NumPy, SciPy, Pandas, Typer. All visual/dashboard/reference
dependencies are extras.

## Known limitations at baseline

- Assistant provider adapters are experimental; no hosted provider is called in
  tests.
- Conv2D/MaxPool2D remain loop-based.
- No adversarial attacks, SHAP adapter, deep RL or hosted deployment.
- Streamlit app is repository-only.
- Diagnostics remain configurable heuristics.

## Baseline conclusion

The reported 1.6.0 state is reproducible: 357 tests pass, lint/format are clean,
both artifacts build and pass `twine check`, and the core dependency set excludes
optional packages.
