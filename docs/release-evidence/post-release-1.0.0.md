# Post-release verification — SKALE 1.0.0

**Date:** 2026-12-11
**Git tag:** `v1.0.0`
**Release commit:** `cd68dfb7e49b479101b5b8bac90f8737765f3f9f`
**PyPI:** https://pypi.org/project/skale.ai/1.0.0/

## Published artifacts

| File | SHA-256 | Size |
| --- | --- | --- |
| `skale_ai-1.0.0-py3-none-any.whl` | `c845ae99ab273fb36beb25a9a09c587ce720d610c1ecfd3595c74d906013c292` | 244,849 bytes |
| `skale_ai-1.0.0.tar.gz` | `7b3a125c4fc8c9695bb31af927c9160d130849171d79ab2bcb3fa6f2d536ba99` | 195,608 bytes |

The PyPI-reported hashes match the locally built and CI-built artifacts.

## Post-release verification from PyPI

Performed in a new virtual environment outside the repository:

```bash
python -m pip install skale.ai
```

| Check | Result |
| --- | --- |
| `import skale` | 1.0.0 |
| `import research_workbench` | 1.0.0 |
| `skale --version` | `skale.ai 1.0.0` |
| `rw --version` | `skale.ai 1.0.0` |
| Dataset → split → model → predict | passed, shape `(30,)` |
| `PredictionAdapter` import | passed |
| `examples/benchmark_suite.py` | passed; 60 executions, mean 0.8333 |
| Optional packages in core import | none |

## CI state at release commit

All jobs green:

- Linux Python 3.11, 3.12, 3.13
- Windows
- macOS (first attempt failed to acquire a runner; retry passed)
- lint, docs `--strict`, core-only, visualization/reference/dashboard extras
- package build + external install
- dependency audit (`pip-audit`)

## Publication note

The tag-only release workflow built and verified the artifacts, but the PyPI
publish job failed with `invalid-publisher` because trusted publishing was not
configured for `skale.ai`.

Publication was completed with a scoped PyPI API token supplied by the release
owner. The token was used only for the upload command, was not written to the
repository or GitHub secrets, and should be revoked.

For future releases, configure a pending/trusted publisher on PyPI:

| Field | Value |
| --- | --- |
| Project | `skale.ai` |
| Owner | `Scandium-Labs` |
| Repository | `Skale` |
| Workflow | `release.yml` |
| Environment | `release` |

## Known limitations at release

- The benchmark-suite aggregate is descriptive; it does not provide confidence
  intervals or between-repetition variance decomposition.
- `timeout_seconds` is recorded metadata, not enforced cancellation.
- Independent external review was not completed; the release owner approved.
- Windows/macOS are covered by CI but were not manually exercised.
- Model archives support a documented `Sequential` subset only.
