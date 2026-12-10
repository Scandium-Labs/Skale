# Pre-release test matrix — SKALE 1.0.0

**Date:** 2026-12-11
**Release candidate:** `ed41e35` plus audit fixes
**Full suite:** 465 passed, 1 skipped

The full suite covers the categories below. Targeted extra-extra runs are listed
separately. This matrix records what was actually executed.

## Core suite

| Area | Coverage | Result |
| --- | --- | --- |
| Unit | Math, data, models, neural engine, training, evaluation, diagnostics, experiments, reporting, CLI | passed |
| Property | Splits, broadcasting, reductions, determinism | passed |
| Numerical | Finite differences, reference implementations, stability, tree-split equivalence | passed |
| Integration | End-to-end workflows, benchmark lifecycle, extension contracts | passed |
| Public API | Imports, signatures, metadata, compatibility namespace | passed |
| Serialization | `.rwmodel`/`.rwcheckpoint` round trips, malformed archives, checksums | passed |
| Security-adjacent | Archive traversal/duplicate/size/object-dtype rejection, remote adapter opt-in and secret redaction | passed |

## Targeted checks

| Check | Command | Result |
| --- | --- | --- |
| Full suite | `python -m pytest` | 465 passed, 1 skipped |
| CLI | `python -m pytest tests/unit/test_cli.py` | passed, including `--version`/`-V` |
| SKALE namespace | `python -m pytest tests/public_api/test_skale_namespace.py` | passed |
| Benchmark protocols | `python -m pytest tests/unit/test_benchmark_suite.py` | 15 passed |
| Serialization | `python -m pytest tests/unit/test_serialization.py` | 13 passed |
| Public surface gaps | `python -m pytest tests/unit/test_public_surface_gaps.py` | 4 passed |
| Model adapters | `python -m pytest tests/unit/test_adapters.py` | 17 passed |
| Visualization extra | `python -m pytest tests/unit/test_visualization.py` | 11 passed |
| Reference extra | `python -m pytest tests/numerical -k reference` | 8 passed |
| Dashboard extra | `python -m pytest tests/integration/test_app_pages.py` | 10 passed |
| Examples | `python scripts/run_examples.py` | 18/18 completed |
| Docs build | `mkdocs build --strict` | passed |
| Wheel external workflow | `python scripts/verify_external_install.py --skip-build` | passed |
| Sdist install | clean venv, `pip install dist/*.tar.gz` | passed |

## Packaging checks

| Check | Result |
| --- | --- |
| Wheel metadata name/version | `skale.ai` / `1.0.0` |
| Console scripts | `rw`, `skale` |
| Top-level packages | `skale`, `research_workbench` |
| Core dependencies | NumPy, SciPy, Pandas, Typer only |
| Optional extras | `visualization`, `dashboard`, `reference`, `dev`, `docs`, `all` |
| `twine check` | wheel and sdist PASSED |
| sdist project files | README, LICENSE, CHANGELOG, SECURITY, ATTRIBUTION included |

## Skipped

- `tests/integration/test_external_install.py` is skipped by default and was run
  explicitly with `SKALE_RUN_EXTERNAL_INSTALL=1` in earlier verification. The
  standalone external verifier was run for the final candidate.

## Not run in this audit

- Windows and macOS CI (Linux-only matrix).
- Real third-party remote model APIs (mocked transports only).
- GPU/CUDA execution.
- Exhaustive dependency-vulnerability scanning (no scanner installed in this
  environment); see the security audit for the residual risk.
