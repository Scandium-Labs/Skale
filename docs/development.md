# Development guide

## Requirements

- Python 3.11, 3.12 or 3.13.
- A platform with NumPy/SciPy wheels (BLAS recommended).
- `git`.

## Clone and install

```bash
git clone https://github.com/Scandium-Labs/Skale.git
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
skale version
skale doctor
python scripts/verify_installation.py
```

## Run the checks

```bash
ruff check .
ruff format --check src tests examples scripts benchmarks app
python -m mypy src
python -m bandit -q -r src app scripts -ll
python scripts/check_version.py
python scripts/check_links.py
python -m compileall -q src tests examples
python scripts/scan_secrets.py
python -m pytest
```

The complete local gate is `make check-all`; it also builds the docs and
requires the `docs` extra (`pip install -e ".[dev,docs]"`).

Focused runs:

```bash
python -m pytest tests/unit -q
python -m pytest tests/numerical -q
python -m pytest tests/integration -q
python -m pytest --cov=research_workbench --cov=skale --cov-report=term-missing --cov-fail-under=84
```

Code coverage is gated in CI at a minimum of 84% for combined `src/research_workbench` and `src/skale` packages.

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
python -c "import skale; print(skale.__version__)"
python scripts/verify_external_install.py --skip-build
```

## Adding features

- Public API changes update `docs/api/public_api.md` and `CHANGELOG.md`.
- New numerical operations need finite-difference tests where differentiable.
- New layers need shape, parameter and gradient tests.
- New diagnostics need positive, negative and insufficient-evidence tests.
- Optional dependencies must stay lazy and raise actionable errors.
- Release evidence goes under `docs/release-evidence/`.

## Repository conventions

- Source lives under `src/research_workbench/`.
- Tests mirror the public surface under `tests/`.
- Optional integrations live behind lazy imports.
- Release evidence lives under `docs/release-evidence/`.
- Performance scripts live under `scripts/` and are not imported by the package.

## Scope discipline

Do not add distributed training, GPU kernels, hosted multi-user services, or
autonomous agents as part of ordinary library changes. Those require separate
design and acceptance criteria.
