# Pre-release architecture and API audit — SKALE 1.0.0

**Date:** 2026-12-11
**Branch:** `audit/pre-release-1.0.0`
**Base commit:** `33d7c5d`
**Scope:** repository structure, public API, subsystem boundaries, test mapping,
benchmark protocols, adapters, archive handling and packaging.

## Method

- Inspected source, tests, docs, packaging and workflows.
- Enumerated the top-level public surface and mapped each export to at least one
  test reference.
- Reviewed the new benchmark-suite, adapter and serialization boundaries.
- Re-ran the full suite, extras subsets, examples, docs build and install tests.
- Ran `pip-audit` in a clean core-only environment.

Line-level coverage was attempted with `pytest-cov`/`coverage`, but the installed
NumPy build raised `cannot load module more than once per process` under
instrumentation. The audit therefore uses behavioural suites and an export-to-test
map rather than a coverage percentage. This is recorded as a tooling limitation,
not a test result.

## Repository structure

| Path | Responsibility |
| --- | --- |
| `src/skale/` | Primary namespace alias over `research_workbench` |
| `src/research_workbench/` | Implementation packages |
| `tests/` | Unit, numerical, public-API and integration tests |
| `examples/` | Executable workflows, including 1.0 additions |
| `docs/` | User, research, extension, security and release docs |
| `scripts/` | Verification, examples, benchmarks, profiling, secret scan |
| `.github/workflows/` | CI matrix, docs, portability, dependency audit, release |

## Subsystem audit

| Subsystem | Public entry points | Boundary assessment | Tests |
| --- | --- | --- | --- |
| `math_engine` | Numerical/calculus/optimisation helpers | Pure functions; no model coupling | numerical, property |
| `data` | Dataset, splits, scalers, generators | No model or metric coupling | unit, property, leakage |
| `models` | Estimators, KMeans, PCA, trees, SVM, boosting | `fit`/`predict` contract | unit, numerical |
| `neural_networks` | Tensor, layers, losses, optimisers | No benchmark coupling | numerical, gradient |
| `training` | Trainer, events, snapshots, checkpoints | Owns lifecycle; does not score | unit, integration |
| `evaluation` | Metrics, evaluators, CV, calibration | Split-aware, no execution | unit, numerical |
| `benchmarking` | `Benchmark`, protocols, suites, statistics | Extends runner; no model internals | unit, integration |
| `adapters` | Prediction/generative/inspection/remote | Capability boundary; no training | unit |
| `diagnostics` | Rules and reports | Evidence-only; no model mutation | unit |
| `experiments` | Registry, manifests, artifacts | Persistence only | unit, integration |
| `serialization` | `.rwmodel`, `.rwcheckpoint` | Data-only; untrusted input boundary | unit, security |
| `reporting` | Markdown/HTML/JSON/model cards | Escapes output; no execution | unit |
| `assistant` | Offline/optional provider | Read-only, opt-in network | unit |
| `cli` | `skale`, `rw` | Thin wrapper; same app object | unit |

No circular import or duplicate implementation was found between `skale` and
`research_workbench`: `skale` re-exports and aliases the same module objects.

## Public API mapping

- Top-level exports: **45**.
- Exports without any test reference at the start of the audit: **5**
  (`DiagnosticError`, `ExperimentTracker`, `NumericalError`, `WorkbenchConfig`,
  `WorkbenchError`).
- After adding `tests/unit/test_public_surface_gaps.py`: **0**. Final full suite: 465 passed, 1 skipped.

This is a reference map, not a claim of exhaustive behavioural coverage. The
authoritative stability inventory is `docs/api/public_api.md`.

## Findings

| ID | Severity | Finding | Status |
| --- | --- | --- | --- |
| A1 | Medium | Archive loader validated dtype against the manifest but did not enforce a floating-only dtype allow-list; complex/integer arrays could reach conversion | **Fixed**; complex arrays now raise `ModelArchiveError`; test added |
| A2 | Medium | Remote adapter had no response size or post-parser type limit | **Fixed**; `max_response_chars` and `str` check; tests added |
| A3 | Low | `skale --version` / `rw --version` were unsupported | **Fixed**; eager `--version`/`-V`; tests |
| A4 | Low | Sdist omitted `CHANGELOG.md` and `SECURITY.md` | **Fixed**; `MANIFEST.in`; final sdist verified |
| A5 | Low | 33 current docs pages used compatibility imports as primary examples | **Fixed**; migrated to `skale` |
| A6 | High (release gate) | Windows and macOS were not tested | **CI job added**; must pass before publication |
| A7 | Medium | No dependency vulnerability scan was recorded | **Resolved for current core deps**; `pip-audit` clean after upgrading pip; CI job added |
| A8 | High (release gate) | No independent external reviewer | **Open**; owner acceptance item |
| A9 | Info | `timeout_seconds` is metadata, not cancellation | Documented limitation; deferred |
| A10 | Info | Suite aggregates are descriptive; no CIs or between-repetition decomposition | Documented; future statistics release |
| A11 | Info | `all` extra self-references `skale.ai` | Valid build; retained for simplicity |
| A12 | Info | Line coverage unavailable due to NumPy/coverage instrumentation conflict | Recorded; behavioural suites used |
| A13 | Medium | Generated `site/` documentation build (166 files) was tracked in Git | **Fixed**; removed from the index and added to `.gitignore` |
| A14 | High (CI) | Ruff 0.17 `UP042` failed on `str, Enum`; package job lacked `twine` | **Fixed**; `StrEnum` and `twine` dev dependency; CI re-run required |

## Dependency audit

Clean core environment (`venv` + wheel):

- Core: NumPy, SciPy, Pandas, Typer.
- Optional: Matplotlib, Plotly, Streamlit, scikit-learn, PyTorch, MkDocs.
- `import skale` loads none of the optional frameworks (subprocess test).
- `pip-audit`: **No known vulnerabilities found** after upgrading the
  environment's `pip`; the only earlier advisories were against `pip` itself.
- `skale-ai` is skipped by the auditor because it is not yet on PyPI.

## Adapter and archive boundaries

- Capability requirements are checked before case execution.
- Inspection adapters restore training mode, recorded shapes and gradients.
- Remote adapters default to no network and redact secrets.
- Archive loading is data-only with entry allow-listing, size limits, checksums,
  shape/dtype matching and operation whitelisting.
- No archive content is used as a filesystem destination.

## Priority recommendations before publication

1. Run the new Windows/macOS CI job and resolve portability failures.
2. Complete an independent reviewer walkthrough.
3. Run the CI dependency-audit job on the release candidate.
4. Rebuild artifacts after the audit fixes and record final checksums.
5. Keep the tag uncreated until the release owner approves.

## Audit conclusion

No unresolved critical correctness or security defect was found in the audited
code after fixes A1–A5. The remaining blockers are external validation gates
(portability CI, independent review, final approval), not known implementation
defects.
