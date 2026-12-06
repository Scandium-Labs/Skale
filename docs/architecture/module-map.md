# Module map

This map records the intended import direction. Arrows mean "may import".

```
cli ───────────────► reporting ───► experiments
 │                      │
 ├──► benchmarking ─────┤
 ├──► assistant         │
 ├──► diagnostics       │
 ├──► training          │
 ├──► models            │
 ├──► data              │
 ├──► visualization     │
 └──► math_engine       │
                        │
neural_networks ◄── training
      │
      └── (NumPy only)

models ◄── evaluation
  │
  └── data, math_engine

benchmarking ──► data, evaluation, models
diagnostics  ──► NumPy only (context objects supplied by callers)
assistant    ──► stdlib HTTP + context shapes; no training/model imports
reporting    ──► experiments + structured report objects
```

## Public modules

| Module | Purpose | Optional deps |
| --- | --- | --- |
| `research_workbench.math_engine` | numerical mathematics | SciPy (fallback exists) |
| `research_workbench.data` | datasets, splits, scalers | Pandas (CSV only) |
| `research_workbench.models` | classical estimators + `Sequential` | none |
| `research_workbench.neural_networks` | autograd, layers, losses, optimisers | NumPy only |
| `research_workbench.training` | trainer, history, events, snapshots, checkpoints | none |
| `research_workbench.visualization` | figures and animations | Matplotlib, Plotly (lazy) |
| `research_workbench.evaluation` | metrics and statistical tests | SciPy (optional) |
| `research_workbench.benchmarking` | comparison protocol and reports | Matplotlib (plots) |
| `research_workbench.diagnostics` | evidence-based rules | NumPy only |
| `research_workbench.experiments` | SQLite registry and artifacts | stdlib SQLite |
| `research_workbench.assistant` | offline explanations + providers | stdlib urllib |
| `research_workbench.reporting` | Markdown/HTML/JSON | none |
| `research_workbench.cli` | `rw` commands | Typer |

## Internal-only modules

- `neural_networks.tensor` — autograd primitives. Public via `Tensor`/`Parameter`,
  but no UI module should manipulate `_prev` or `_backward` directly.
- `neural_networks.losses` — public classes; target alignment via `targets`.
- `training.recording` — snapshot internals; use `RecordingPolicy` and `SnapshotStore`.
- `diagnostics.rules` — individual rules; use `ModelDiagnostics` or the exported
  rule classes.
- `experiments.tracker` — SQLite details; use `ExperimentRegistry`.
- `benchmarking.reports` — renderers; use `results.report()`.

## Boundaries that must not be crossed

1. Core engines (math, data, models, nn, training, diagnostics) must not import
   Streamlit, an LLM SDK, or the CLI.
2. Visualisation must not mutate model/optimiser state.
3. Reporting must not compute metrics; it renders structured results.
4. The assistant must not import the trainer or execute experiments.
5. The UI, when added, calls a facade — never internal tensor operations.

## Storage boundaries

| Data | Location | Format |
| --- | --- | --- |
| Experiment metadata | `outputs/experiments.sqlite` | SQLite |
| Reports | caller-selected path | Markdown / HTML / JSON |
| Checkpoints | caller-selected path | `.npz` (arrays + JSON metadata) |
| Large artifacts | file system | `.npy`, `.npz`, `.png`, `.gif` |
| Recording snapshots (planned) | file system + SQLite references | compressed arrays |

SQLite never stores raw model tensors.
