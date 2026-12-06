# Milestone 3 evidence — Interactive Research Lab MVP

Branch: `feat/research-lab-dashboard`  
Date: 2026-12-06  
Previous commit: `ef458be` (Milestone 2, 214 tests)

## Result

| Check | Result |
| --- | --- |
| Tests | **230 passed** |
| Ruff (`ruff check .`) | clean |
| Ruff format check | clean |
| Secret scan | clean |
| AppTest pages | 7/7 load without exception |
| AppTest interactions | Math Explorer, Diagnosis Lab, Model Studio training |
| Offline default | yes, no API key required |

## Delivered

### Facade

`app/services/workbench_facade.py` exposes:

- `math_view`, `function_table`
- `optimisation_view`
- `parameter_count`, `run_training`
- `list_experiments`, `compare_experiments`
- `diagnose_scenario`
- `assistant_explanation`, `assistant_concepts`
- `architecture_figure`, `training_history_figure`

The facade is the only library entry point used by pages.

### Pages

1. `Home.py` — recent runs, workflow map, explicit demo button.
2. `01_Math_Explorer.py` — whitelisted functions only; derivative, tangent, table.
3. `02_Optimisation_Lab.py` — objective/optimiser controls, recorded trajectory.
4. `03_Model_Studio.py` — MLP builder, parameter count, training, curves,
   architecture, diagnostics, report path.
5. `04_Diagnostics.py` — deterministic scenarios, evidence panels, ranked
   proposals marked “approval required”.
6. `05_Experiment_Compare.py` — multi-select runs, metric comparison, dataset
   mismatch warning.
7. `06_Assistant.py` — offline explanations; provider is opt-in.

### Safety and UX rules enforced

- Training runs only on an explicit button click.
- No arbitrary Python execution from the UI; Math Explorer uses a whitelist.
- No secrets in session state; provider configuration is environment-only.
- AI is off by default and clearly labelled.
- Expensive snapshot recording is bounded by the trainer policy.
- Metrics displayed carry the experiment ID and dataset identity.

### Tests added

| File | Tests |
| --- | ---: |
| `tests/unit/test_facade.py` | 6 |
| `tests/integration/test_app_pages.py` | 10 |
| **Suite total** | **230** |

## Fix found during UI work

`visualization.plot_loss_surface` passed an `Objective`'s vector function directly
to a grid that expects a scalar `f(x, y)`. It now wraps the objective with
`obj.value([x, y])`. The facade uses the same wrapper for contour plots.

## Not in this milestone

- Safe cancellation of a running trainer.
- Server-side job queue or multi-user isolation.
- Persisting dashboard session state across process restarts.
- Authentication.
- Custom architecture graph editor.

These are documented in `docs/dashboard.md` and should not be implied by the UI.
