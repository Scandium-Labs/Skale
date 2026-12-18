# Interactive Research Lab

The dashboard is an **optional interface** on top of the Python library. It does
not compute metrics, train models or diagnose runs itself; it calls the service
facade in `app/services/workbench_facade.py`.

## Run locally

```bash
python -m pip install -e ".[dashboard,visualization]"

# dashboard installs Streamlit.
# visualization installs Matplotlib and Plotly.
# Both extras are needed for the complete dashboard experience.

streamlit run app/Home.py
```

The default path is fully offline. No API key is required.

> The Streamlit launcher lives outside `src/`. Run it from a repository checkout.
> The PyPI wheel ships the library and CLI; it does not ship the dashboard pages.

## Pages

| Page | Purpose | Data source |
| --- | --- | --- |
| Home | Recent experiments, workflow map, small demo run | Experiment registry |
| Math Explorer | whitelisted function, numerical derivative, tangent, sampled table | `Calculus`, `plot_function` |
| Optimisation Lab | objective, optimiser, trajectory, loss table | `gradient_descent`, Plotly contour |
| Model Studio | constrained MLP builder, parameter count, training, curves, diagnostics | `Trainer`, `ModelDiagnostics` |
| Diagnosis Lab | deterministic failure scenarios, evidence panels, ranked proposals | `diagnose` |
| Experiment Compare | select saved runs, compare metrics, flag incompatible datasets | `ExperimentRegistry.compare` |
| AI Assistant | Explains machine-learning concepts, summarizes saved experiments, and proposes next experiments. Offline by default; an optional configured AI provider may use a network connection. | `ResearchAssistant` |

## Boundary rules


- Application logic is accessed through `services.workbench_facade`.
  Pages may also import UI and presentation libraries, but they do not
  directly implement training, optimisation or metric calculations.
- Training starts only from an explicit button click. Streamlit reruns do not
  start duplicate jobs.
- A completed run is stored in session state by run ID and in the SQLite registry.
- Rendering consumes `History` and snapshots; it never steps the optimiser.
- AI is disabled by default. Enabling a provider is an explicit checkbox and may
  contact a local or remote endpoint.

## Experiment storage

| Item | Path |
| --- | --- |
| Registry | `outputs/ui/experiments.sqlite` |
| HTML reports | `outputs/ui/reports/<experiment-id>.html` |
| Snapshots | in memory for the run; exportable through the library |

`outputs/` is gitignored.

## Testing

```bash
pytest tests/unit/test_facade.py          # no Streamlit needed
pytest tests/integration/test_app_pages.py  # AppTest; skipped without the dashboard extra
```

AppTest verifies that all seven dashboard pages load successfully. Dedicated
interaction tests cover Math Explorer function selection, Diagnosis Lab scenario
switching and a Model Studio training run. The other pages currently have
page-loading smoke tests.

## Deployment checklist

- [x] Declared optional `dashboard` (`streamlit`) and `visualization` (`matplotlib`, `plotly`) extras.
- [x] No absolute local paths required.
- [x] No secrets in the repository; `.env.example` contains placeholders only.
- [x] Default demo works without API keys or internet.
- [x] Training is user-initiated and bounded by the page controls.
- [x] Errors are shown with `st.error`; exceptions are not dumped into the UI.
- [x] Pages have automated smoke tests.
- [ ] Multi-user hosted execution and job queues are out of scope.
- [ ] Safe cancellation is not yet supported by the trainer.

## Limitations

The lab is a single-user research interface. It is suitable for small synthetic
demonstrations and local inspection. It is **not** a multi-tenant service, a GPU
job runner, or a replacement for a production experiment platform. Streamlit
Community Cloud can host the demo; it should not be used for long or private
training workloads.
