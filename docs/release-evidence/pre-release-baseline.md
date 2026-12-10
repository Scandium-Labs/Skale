# Pre-release baseline — SKALE 1.0.0

**Date:** 2026-12-11
**Candidate commit:** `ed41e357d0f8e56192e3ee279f71739b53e8debe`
**Branch:** `main`
**Remote:** `https://github.com/Scandium-Labs/Skale` (`origin/main` at the same commit)
**Release tags:** none
**Working tree at freeze:** clean

## Environment

| Field | Value |
| --- | --- |
| Python | 3.13.9 |
| Platform | Linux-7.0.0-42-generic x86_64 |
| NumPy | 2.5.3 |
| SciPy | current environment wheel |
| Install mode | editable `skale.ai` 1.0.0 for audit; wheel/sdist for install tests |

## Baseline verification

| Check | Command | Result |
| --- | --- | --- |
| Tests | `python -m pytest` | **458 passed at freeze; 465 after audit test additions** (1 skipped) |
| Skip reason | `SKALE_RUN_EXTERNAL_INSTALL` not set | external install exercised separately |
| Lint | `ruff check .` | passed |
| Format | `ruff format --check src tests examples scripts app` | 228 files formatted |
| Compile | `python -m compileall -q src tests examples scripts` | passed |
| Secret scan | `python scripts/scan_secrets.py` | no obvious secrets |
| Docs build | `mkdocs build --strict` | passed |
| Examples | `python scripts/run_examples.py` | all 18 examples completed |

## Candidate artifacts

Built from the audited release-candidate tree (freeze commit plus the audit fixes recorded below):

```text
c845ae99ab273fb36beb25a9a09c587ce720d610c1ecfd3595c74d906013c292  skale_ai-1.0.0-py3-none-any.whl  (240 KB)
7b3a125c4fc8c9695bb31af927c9160d130849171d79ab2bcb3fa6f2d536ba99  skale_ai-1.0.0.tar.gz          (192 KB)
```

`twine check` passed for both artifacts.

## Wheel metadata

```text
Name: skale.ai
Version: 1.0.0
Requires-Python: >=3.11
Core: numpy, scipy, pandas, typer
Console scripts: rw, skale
Top-level packages: skale, research_workbench
```

## Install tests

| Test | Result |
| --- | --- |
| Clean venv wheel install | `skale` and `research_workbench` report 1.0.0 |
| `skale --version` / `rw --version` | both print `skale.ai 1.0.0` |
| Wheel external workflow | passed; suite hash `0c3d773d605d8a17`, 10 executions, no optional imports |
| Clean venv sdist install | passed; imports and CLI work |

## Known warnings

- Matplotlib animation cleanup warning during visualization tests.
- Torch NVML warning in environments without CUDA.
- scikit-learn Liblinear convergence warning in optional reference tests.

These are environment/test warnings, not release-blocking failures.

## Audit findings fixed before final candidate

1. `--version` / `-V` was not supported by either CLI name; added as an eager
   option while retaining the `version` command.
2. `CHANGELOG.md` and `SECURITY.md` were absent from the sdist; added
   `MANIFEST.in`, and the final sdist includes them.
3. Primary documentation still used `research_workbench` imports in 33 pages;
   migrated to `skale` imports. Compatibility remains documented.
4. Archive loading did not enforce a floating-only parameter dtype; complex and
   integer arrays are now rejected.
5. Remote adapters had no response size or post-parser type limit;
   `max_response_chars` and a `str` check were added.
6. The generated `site/` build (166 files) was tracked in Git; it is now removed
   from the index and ignored.
7. CI used a newer Ruff that flagged `str, Enum` (`UP042`), and the package job
   did not install `twine`; both are fixed and require a green CI run.

## Reproduction commands

```bash
python -m pytest
ruff check .
ruff format --check src tests examples scripts app
python -m compileall -q src tests examples scripts
python scripts/scan_secrets.py
mkdocs build --strict
python scripts/run_examples.py
python -m build
python -m twine check dist/*
python scripts/verify_external_install.py --skip-build
```
