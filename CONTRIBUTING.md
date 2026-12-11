# Contributing to SKALE

SKALE is maintained by Scandium Labs. Issues and pull requests are welcome.

## Before you start

- Bug reports and feature requests go to [GitHub Issues](https://github.com/Scandium-Labs/Skale/issues).
- Usage questions go to [GitHub Discussions](https://github.com/Scandium-Labs/Skale/discussions).
- Security problems must not be filed publicly. Follow [SECURITY.md](SECURITY.md).

For a change that affects public behaviour, open an issue first so the design can
be agreed before you write code.

## Development setup

```bash
git clone https://github.com/Scandium-Labs/Skale.git
cd Skale
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
```

Python 3.11 or newer is required.

## Checks

Every pull request must pass the same checks CI runs:

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check src tests examples scripts app
python scripts/scan_secrets.py
python -m mkdocs build --strict
```

A change that adds user-facing behaviour should also update the docs and add a
CHANGELOG entry under an unreleased heading.

## Code conventions

- Public functions and classes get a docstring in numpydoc style, with a
  `Parameters` section for arguments and a `Returns` section unless the function
  returns `None`.
- Core algorithms use NumPy only. scikit-learn and PyTorch belong in tests as
  references, not in the import path of `import skale`.
- Tests live under `tests/`. Numerical changes need a finite-difference or
  reference check, not only a smoke test.
- Keep changes scoped. A pull request that mixes a refactor with a behaviour
  change is hard to review and is usually asked to split.

## Licensing

Contributions are accepted under the Apache License 2.0, the same licence as the
project. By opening a pull request you confirm you wrote the code or that its
source and licence are stated in the pull request.
