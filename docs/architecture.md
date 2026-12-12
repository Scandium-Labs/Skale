# Architecture

## Layering

```
Public API
   │
   ├── math_engine      NumPy only (SciPy optional for reference statistics)
   ├── data             NumPy, Pandas for CSV
   ├── models           data + math_engine + evaluation
   ├── neural_networks  NumPy only
   ├── training         neural_networks
   ├── visualization    Matplotlib/Plotly, imported lazily
   ├── evaluation       NumPy
   ├── benchmarking     data + evaluation + models
   ├── diagnostics      NumPy only
   ├── experiments      stdlib SQLite + NumPy
   ├── assistant        providers via stdlib HTTP; offline library
   ├── reporting        experiment/report objects
   └── cli              wires the surface
```

Rules:

- **No cycles.** Diagnostics never import training; the assistant never imports the trainer.
- **No hidden global state.** Seeds are explicit; the trainer owns its RNG.
- **Lazy heavy imports.** Matplotlib and Plotly are imported inside plotting functions, so simply importing the library is fast and headless-safe.
- **Optional integrations stay optional.** scikit-learn, PyTorch, Streamlit and LLM providers are never required.

## Data flow: training

```
Dataset → validation → split → preprocessing (fit on train only)
        → model + initialiser → forward → loss → backward
        → gradient clipping → optimiser step
        → metrics → validation → checkpoint / early stopping
        → diagnostics → experiment record → report
```

## Data flow: diagnostics

```
History + predictions + optional split arrays
        │
        ▼
DiagnosticContext (all evidence, missing fields allowed)
        │
        ▼
Rules (each independent, failure isolated)
        │
        ▼
DiagnosticResult[] (evidence, causes, experiments)
        │
        ├── sort by severity/confidence
        ├── rank recommended experiments
        └── report / assistant / proposals
```

## Data flow: assistant

```
Question
   │
   ▼
Context builder — only measured values
   │
   ├── offline: curated explanations + evidence templates
   └── provider: system prompt + evidence package
          │
          ▼
      response with observations separated from hypotheses
```

## Failure isolation

- A broken diagnostic rule is recorded in `report.notes`; other rules still run.
- A metric failure inside `Trainer` is recorded as `NaN` with a warning, rather
  than aborting training. `Benchmark` metric failures propagate by default;
  `on_metric_error="nan"` opts into the recorded-`NaN` behaviour.
- A provider failure falls back to the offline explanation and appends a note.
