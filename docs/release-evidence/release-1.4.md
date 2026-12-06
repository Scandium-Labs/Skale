# Release evidence — 1.4.0

Date: 2026-12-06  
Branch: `feat/assistant-context-api`  
Baseline: `8669360` (1.3.0, 329 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **338 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile / secret scan | clean |
| `examples/research_workflow.py` | executes |
| `examples/rl_gridworld.py` | executes |
| Wheel + sdist | built |
| Clean venv install | version 1.4.0 |
| Optional packages absent | Streamlit, Matplotlib, Plotly, Torch, sklearn |

## Research workflow

- `cross_validate` fits a fresh estimator per fold with a recorded shuffle seed.
- Returns per-fold values, mean and sample standard deviation.
- Permutation importance identifies signal vs noise features.
- Partial dependence supports predicted probabilities.
- Noise robustness reports clean, noisy mean/std and relative drop.

## RL foundations

- Deterministic `GridWorld` with walls/obstacles.
- Value iteration and policy iteration agree on the 3×3 grid.
- Greedy value/policy paths reach the goal.
- Q-learning and SARSA reach the goal with a deterministic seed.
- Scope is tabular only; no deep RL.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/unit/test_research_workflow.py` | 5 |
| `tests/unit/test_rl.py` | 4 |
| **Total suite** | **338** |

## Known limitations

- Robustness covers additive Gaussian noise only.
- Interpretability is model-agnostic and not causal.
- Cross-validation does not replace a held-out test set.
- RL is finite, deterministic and tabular.

## Build and clean-install evidence

```text
dist/ai_research_workbench-1.4.0-py3-none-any.whl   197 KB
dist/ai_research_workbench-1.4.0.tar.gz             145 KB

version: 1.4.0
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
research workflow example: completed
RL example: completed
twine check: wheel PASSED, sdist PASSED
```
