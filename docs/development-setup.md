# Development setup

## Requirements

- Python 3.11, 3.12 or 3.13.
- A platform with NumPy/SciPy wheels (BLAS recommended).
- `git`.

## Clone and install

```bash
git clone https://github.com/ScandiumLabs-in/Skale.git
cd Skale
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The editable install uses the distribution name `skale.ai`, the primary import
namespace `skale`, and the CLI `skale` (with the historical `rw` alias).

## Verify the environment

```bash
rw version
rw doctor
python scripts/verify_installation.py
```

## Run the checks

```bash
ruff check .
ruff format --check src tests examples scripts app
python -m compileall -q src tests examples
python -m pytest
```

Focused runs:

```bash
python -m pytest tests/unit -q
python -m pytest tests/numerical -q
python -m pytest tests/integration -q
```

## Run examples

```bash
python examples/quickstart.py
python examples/research_workflow.py
python examples/recurrent_layers.py
python scripts/run_examples.py
```

## Optional extras

```bash
python -m pip install -e ".[visualization]"
python -m pip install -e ".[dashboard]"
python -m pip install -e ".[reference]"
```

Test extras independently. Do not assume the core install has them.

## Build and inspect artifacts

```bash
python -m build
python -m twine check dist/*
sha256sum dist/*
```

Install the wheel into a fresh environment before release:

```bash
python -m venv /tmp/skale-wheel-check
source /tmp/skale-wheel-check/bin/activate
python -m pip install --upgrade pip
python -m pip install dist/*.whl
python -c "import research_workbench; print(research_workbench.__version__)"
python scripts/verify_external_install.py --skip-build
```

## Repository conventions

- Source lives under `src/research_workbench/`.
- Tests mirror the public surface under `tests/`.
- Optional integrations live behind lazy imports.
- Release evidence lives under `docs/release-evidence/`.
- Performance scripts live under `scripts/` and are not imported by the package.
