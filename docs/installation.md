# Installation

## Requirements

- Python 3.11, 3.12 or 3.13.
- A C/BLAS-compatible NumPy/SciPy wheel for your platform.

## Base install

```bash
python -m pip install ai-research-workbench
```

Core dependencies: NumPy, SciPy, Pandas and Typer. The core package does not
require Streamlit, Matplotlib, Plotly, PyTorch, scikit-learn or an LLM provider.

Verify:

```bash
rw doctor
python scripts/verify_installation.py
```

## Optional extras

```bash
pip install "ai-research-workbench[visualization]"   # Matplotlib + Plotly
pip install "ai-research-workbench[dashboard]"       # Streamlit demo client
pip install "ai-research-workbench[reference]"       # scikit-learn + PyTorch references
pip install "ai-research-workbench[dev]"             # tests, lint, build
```

## Development install

```bash
git clone <repository>
cd ai-research-workbench
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Missing optional dependency

Visualisation functions raise an `ImportError` naming the `visualization` extra.
The dashboard requires the `dashboard` extra and is run from a repository checkout:

```bash
streamlit run app/Home.py
```

## Offline use

No installation step requires network access at runtime. Core mathematics,
training, evaluation, diagnostics, experiments and reports work offline. AI
providers are opt-in and require separate configuration.
