# Installation

## Requirements

- Python 3.11, 3.12, 3.13 or 3.14. Python 3.15 is a preview.
- A C/BLAS-compatible NumPy/SciPy wheel for your platform.

## Base install

```bash
python -m pip install skale.ai
```

Core dependencies: NumPy, SciPy, Pandas and Typer. The core package does not
require Streamlit, Matplotlib, Plotly, PyTorch, scikit-learn or an LLM provider.

Verify:

```bash
skale doctor
# historical alias: rw doctor
python scripts/verify_installation.py
```

## Optional extras

```bash
pip install "skale.ai[visualization]"   # Matplotlib + Plotly
pip install "skale.ai[dashboard]"       # Streamlit demo client
pip install "skale.ai[reference]"       # scikit-learn + PyTorch references
pip install "skale.ai[dev]"             # tests, lint, build
```

The `reference` extra is for numerical reference tests and the benchmark
collection; it is not required for normal SKALE use.

## Development install

```bash
git clone <repository>
cd Skale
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
