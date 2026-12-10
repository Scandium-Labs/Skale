# Pre-release external-user dry run — SKALE 1.0.0

**Date:** 2026-12-11
**Candidate:** `audit/pre-release-1.0.0` / `23c8754` plus local verification
**Type:** Internal dry run. **This does not satisfy the independent-review gate.**

## Purpose

Simulate the documented external-user path without relying on the source
checkout, and record usability problems before asking an independent reviewer.

## Environment

- Fresh virtual environment outside the repository.
- Installed from the built wheel (`skale_ai-1.0.0-py3-none-any.whl`).
- Working directory outside the repository so the checkout cannot shadow the
  installed package.
- Core install only; no visualization, dashboard, reference or provider extras.

## Walkthrough

| Step | Result |
| --- | --- |
| `pip install <wheel>` | passed |
| `import skale` | 1.0.0 |
| `import research_workbench` | 1.0.0; same modules |
| `skale --version` / `rw --version` | `skale.ai 1.0.0` |
| README install/quickstart path | passed via external verifier |
| Data → split → preprocess → MLP → train | completed |
| Evaluate on declared test split | accuracy 0.8833 (smoke run) |
| Diagnostics | report generated |
| Classical benchmark | completed |
| Benchmark protocol/suite | 10 executions, suite hash `0c3d773d605d8a17` |
| Save/load `.rwmodel` | prediction-equivalent; 1645-byte archive |
| Experiment report | Markdown/JSON generated |
| Optional imports in core workflow | none |
| Sdist install and CLI | passed in a separate environment |
| Sdist → wheel rebuild | passed; contains `skale` and `research_workbench` |

## Workflows validated

- `.github/workflows/tests.yml` parses; jobs: lint, test, docs, portability,
  dependency-audit, core-only, extras, package.
- `.github/workflows/release.yml` parses; trigger is `v*` tags; jobs:
  verify-and-build, publish.
- Sdist can rebuild a wheel containing both namespaces.

## Usability observations

- The install command `pip install skale.ai` cannot be exercised from PyPI
  before the first publication. The wheel path is documented for candidates.
- README clearly states distribution, import and CLI names.
- Compatibility imports and the `rw` alias are documented and work.
- Documentation links resolve in the strict MkDocs build.
- No blocking usability defect was found in this dry run.

## What an independent reviewer must still confirm

- Install/quickstart without author assistance.
- Interpretation of benchmark output and limitations.
- Following one extension guide end to end.
- Reporting any confusing or missing documentation.

**Independent review status: OPEN.**
