# ADR 007 — Compatibility and dependency policy

## Status

Accepted.

## Decision

- Supported Python: 3.11, 3.12, 3.13.
- Core runtime dependencies: NumPy, SciPy, Pandas, Typer.
- `visualization` extra: Matplotlib, Plotly.
- `dashboard` extra: Streamlit.
- Optional extras:
  - `dev`: pytest, pytest-cov, hypothesis, ruff.
  - `reference`: scikit-learn, PyTorch.
  - `app`: Streamlit (reserved for Phase 8).
- Core engines never import an optional dependency at module import time.
  Matplotlib/Plotly are imported lazily inside plotting functions.
- Version ranges are declared with lower bounds; the CI matrix tests the
  supported Python versions.
- Lock files are environment-specific and are not the source of truth for the
  library contract.

## Verification

- `ruff check .` must pass.
- `pytest` must pass on all supported Python versions.
- `python scripts/verify_installation.py` must pass with core dependencies only.
- Optional integrations are tested only when installed; their absence must not
  break core imports.
