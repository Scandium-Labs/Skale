# Release 1.12.0 — Developer experience and release engineering

**Release date:** 2026-12-10
**Base:** 1.11.0
**Branch:** `main`

## Scope

1.12.0 proves that an external Python developer can install SKALE, use the public
API, extend it and reproduce an example experiment. It adds no model families or
backends.

## External install

`scripts/verify_external_install.py`:

1. builds a wheel (or uses an existing one with `--skip-build`);
2. creates a fresh virtual environment;
3. installs the wheel and its declared dependencies (no repository checkout);
4. checks runtime and distribution versions agree;
5. runs the `rw` CLI;
6. runs a workflow covering data, splits, preprocessing, an MLP, training,
   evaluation, diagnostics, benchmarking, an experiment report and a model
   archive round trip;
7. asserts that optional packages were not imported.

Integration test: `tests/integration/test_external_install.py` (opt-in with
`SKALE_RUN_EXTERNAL_INSTALL=1`).

## Extension contracts

Executable tests mirror the guides under `docs/extending/`:

| Extension point | Tested behaviour |
| --- | --- |
| Estimator | `fit`/`predict`, mixin `score`, benchmark compatibility |
| Metric | Callable benchmark metric and typed `MetricRecord` |
| Diagnostic rule | Trigger, no-trigger and report serialization |
| Optimiser | Update equation, `state_dict`, `reset_state` |
| Layer parameters | Tensor/Parameter forward and gradient |
| Assistant provider | Enabled generation and offline fallback |

## Documentation

Added:

- `docs/contributing.md`
- `docs/development-setup.md`
- `docs/release-process.md`
- `docs/extending/add-an-estimator.md`
- `docs/extending/add-a-layer.md`
- `docs/extending/add-an-optimizer.md`
- `docs/extending/add-a-metric.md`
- `docs/extending/add-a-diagnostic.md`
- `docs/extending/add-a-benchmark.md`
- `docs/extending/add-a-visualizer.md`
- `docs/extending/add-an-assistant-provider.md`

Updated installation, stability, compatibility, public API inventory, navigation
and changelog.

## CI and release automation

- Lint job: compile, Ruff check, format check, secret scan.
- Test matrix: Python 3.11, 3.12, 3.13 across unit, numerical and integration
  suites.
- Core-only job: installs the package without extras and checks the optional
  import boundary.
- Extras matrix: visualization, reference and dashboard independently.
- Package job: build, `twine check`, checksums, fresh-venv wheel install and
  external-install verification.
- Release workflow: tag-only, verifies tag against `_version.py`, runs the full
  suite, builds and publishes through a protected `release` environment.

## Verification checklist

- [x] `python -m pytest`
- [x] `ruff check .`
- [x] `ruff format --check`
- [x] `python -m compileall -q src tests examples`
- [x] `python scripts/scan_secrets.py`
- [x] `python -m build`
- [x] `python -m twine check dist/*`
- [x] Wheel installed in a fresh virtual environment
- [x] `examples/quickstart.py`
- [x] `scripts/verify_external_install.py`

## Known limitations

- The external-install script requires network access for dependencies unless the
  environment already provides them.
- Dashboard and reference extras are tested separately; they are not part of the
  core contract.
- CI runs on Linux; Windows and macOS are not yet in the matrix.
- Benchmark packs for specific research domains remain post-1.12 work.

## Recorded verification (2026-12-10)

Environment: Linux x86_64, Python 3.13.9, NumPy 2.5.3.

| Check | Result |
| --- | --- |
| `pytest` | **420 passed, 1 skipped** (opt-in external install) |
| External-install integration test | passed with `SKALE_RUN_EXTERNAL_INSTALL=1` |
| `ruff check .` | passed |
| `ruff format --check` | 215 files formatted |
| `compileall` | passed |
| Secret scan | no obvious secrets found |
| `twine check` | wheel and sdist PASSED |
| Clean-venv wheel install | `research_workbench.__version__` = 1.12.0 |
| `rw version` in clean venv | `ai-research-workbench 1.12.0` |
| External workflow | accuracy 0.883, archive 1645 bytes, no optional imports |

### Artifacts

```text
f39a3641ec4c9f85087440f72376496dcb56934ca7da40fcd45147d90ceffc41  ai_research_workbench-1.12.0-py3-none-any.whl  (220 KB)
cbef781ba16db2e1c725ddb5b7b2c0671678f03e1b550520805340fd0dad6580  ai_research_workbench-1.12.0.tar.gz      (161 KB)
```

Checksums identify the artifacts built for this evidence entry; a later rebuild
may produce different ZIP timestamps and therefore different checksums.
