# ADR 008 — Optional visualisation and dashboard dependencies

## Status

Accepted (0.3.0).

## Context

The 0.2.0 wheel listed Matplotlib and Plotly as core runtime dependencies even
though their imports were already lazy. This contradicted the Python-first
contract: a user should be able to install the library, import the core, train a
model and run diagnostics without a plotting stack or a web framework.

Pydantic was also listed but not used by any public or internal path.

## Decision

Core runtime dependencies are limited to:

- NumPy
- SciPy
- Pandas
- Typer

Optional extras:

- `visualization`: Matplotlib, Plotly
- `dashboard`: Streamlit
- `reference`: scikit-learn, PyTorch
- `dev`: test, lint and build tooling

Matplotlib and Plotly are imported only inside visualisation functions. Missing
packages raise an actionable `ImportError` naming the `visualization` extra.

Streamlit is imported only by `app/`. The library never imports it.

## Verification

- `tests/public_api/test_import_contract.py` blocks optional packages and imports
  the core in a subprocess.
- Distribution metadata is checked to ensure no optional packages appear as
  unconditional dependencies.
- A clean virtual environment installs the wheel and trains a model without
  Matplotlib, Plotly, Streamlit, Torch or scikit-learn.

## Consequences

- `pip install ai-research-workbench` is lightweight and headless by default.
- Plot examples must install the `visualization` extra.
- The dashboard requires the `dashboard` extra and runs from a checkout.
- Adding a new core dependency requires an ADR update and clean-install evidence.
