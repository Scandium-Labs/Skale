# Development guide

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quality commands

```bash
python -m compileall -q src app
ruff check .
ruff format --check src tests examples scripts app
python -m pytest
python scripts/scan_secrets.py
python scripts/verify_installation.py
```

## Examples

```bash
python examples/quickstart.py
python examples/research_workflow.py
python examples/recurrent_layers.py
python scripts/run_examples.py
```

## Packaging

```bash
python -m build
python -m twine check dist/*
```

Install the built wheel into a clean virtual environment and run the quickstart
before publishing.

## Adding features

- Public API changes update `docs/api/public_api.md` and `CHANGELOG.md`.
- New numerical operations need finite-difference tests where differentiable.
- New layers need shape, parameter and gradient tests.
- New diagnostics need positive, negative and insufficient-evidence tests.
- Optional dependencies must stay lazy and raise actionable errors.
- Release evidence goes under `docs/release-evidence/`.

## Scope discipline

Do not add distributed training, GPU kernels, hosted multi-user services, or
autonomous agents as part of ordinary library changes. Those require separate
design and acceptance criteria.
