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
make check
make docs
python -m pytest --cov=research_workbench --cov=skale --cov-fail-under=84
```

`make check` runs compileall, Ruff, mypy, Bandit, the link and version checks,
pytest, the secret scanner and the installation smoke test. Code coverage on
`src/research_workbench` and `src/skale` is gated in CI at a minimum 84% floor.
`make docs` runs `mkdocs build --strict`. Run the gitleaks check as well when the
binary is available:

```bash
gitleaks detect --no-git --source . --config .gitleaks.toml --redact --no-banner
```

A change that adds user-facing behaviour should also update the docs and add a
CHANGELOG entry under an unreleased heading.

## Open contributor issues

Issues are grouped with labels so contributors can find work that matches their
interests:

- [`good first issue`](https://github.com/Scandium-Labs/Skale/labels/good%20first%20issue) — small, well-bounded tests and docs fixes.
- [`help wanted`](https://github.com/Scandium-Labs/Skale/labels/help%20wanted) — larger or open-ended improvements.
- [`scientific-validation`](https://github.com/Scandium-Labs/Skale/labels/scientific-validation) — metric, splitter, calibration and numerical reference checks.
- [`benchmarks`](https://github.com/Scandium-Labs/Skale/labels/benchmarks) — reproducible benchmark scripts and protocol coverage.
- [`security`](https://github.com/Scandium-Labs/Skale/labels/security) — verification, dependencies and hardening.
- [`documentation`](https://github.com/Scandium-Labs/Skale/labels/documentation) — guides, drift fixes and examples.
- [`tooling`](https://github.com/Scandium-Labs/Skale/labels/tooling) — CI, typing and developer experience.

Comment on an issue to claim it before starting, and keep pull requests scoped
to one issue where practical. See the
[issue tracker](https://github.com/Scandium-Labs/Skale/issues) for the current
list.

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
