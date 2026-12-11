# Release 1.0.1 (skale.ai) — Apache-2.0 relicensing

**Release date:** 2026-12-11
**Base:** 1.0.0 (`cd68dfb`)
**Branch:** `main`

## Scope

1.0.1 is a metadata-only release. It exists for one reason: PyPI release
metadata is immutable, so the licence shown on the project page can only change
by publishing a new version. No public API, behaviour, dependency or schema
changed.

The project moved from the MIT licence to the Apache License 2.0.

## Why Apache-2.0

- Explicit patent grant. MIT is silent on patents; Apache-2.0 grants a patent
  licence from contributors and terminates it for patent litigation.
- Trademark clause. Apache-2.0 does not grant rights to the licensor's names or
  logos, so the Scandium Labs name is not licensed along with the code.
- Clear statement of changes. Redistributors must state that they modified
  files, which makes downstream forks easier to audit.

## Changes

| File | Change |
| --- | --- |
| `LICENSE` | Replaced the MIT text with the unmodified Apache-2.0 text; the appendix copyright line is filled in for Shamique Khan (Scandium Labs) |
| `pyproject.toml` | `license = "Apache-2.0"` and `license-files = ["LICENSE"]` using the PEP 639 SPDX form; removed the deprecated `license = { text = ... }` table and the `License :: OSI Approved` classifier |
| `pyproject.toml` | `build-system.requires` raised to `setuptools>=77.0.0`, the first version with PEP 639 support |
| `ATTRIBUTION.md` | States the repository's own licence and relabels the table column to "Source licence" |
| `README.md` | Licence sentence |
| `docs/security/pre-release-security-audit.md` | Licence row and the license/attribution note |
| `tests/unit/test_benchmark_suite.py` | Suite fixture `license` value |

The `MIT` entries in the `ATTRIBUTION.md` table are unchanged. They describe the
licences of the upstream projects the patterns were adapted from, not the
licence of this repository.

### PEP 639 metadata

Because the project previously used the legacy licence table and classifier,
the built metadata now differs in shape as well as value:

| | 1.0.0 | 1.0.1 |
| --- | --- | --- |
| Core metadata | 2.3 | 2.4 |
| Licence field | `License: MIT` | `License-Expression: Apache-2.0` |
| Classifier | `License :: OSI Approved :: MIT License` | none (deprecated by PEP 639) |
| Licence file | `dist-info/licenses/LICENSE` | `dist-info/licenses/LICENSE` |

## Evidence

| Check | Result |
| --- | --- |
| `python -m pytest` | 465 passed, 1 skipped |
| `ruff check .` | clean |
| `ruff format --check src tests examples scripts app` | 229 files already formatted |
| `python scripts/scan_secrets.py` | clean |
| `mkdocs build --strict` | clean |
| `python -m build` | wheel and sdist built |
| `python -m twine check dist/*` | both PASSED |
| `scripts/verify_external_install.py --skip-build` | metadata 1.0.1, runtime 1.0.1, external install OK |

### Artifacts

Checksums of the artifacts as published to PyPI, read back from the PyPI JSON
API. Python builds are not byte-reproducible, so the values differ from a local
build; these are the authoritative published values.

| Artifact | SHA-256 |
| --- | --- |
| `skale_ai-1.0.1-py3-none-any.whl` | `fae62e863f0214c877b9ec3eb93265a62bc39cca0786038c99f821df98f480ee` |
| `skale_ai-1.0.1.tar.gz` | `e2b75216cab8e1e32a5245ba50214140618920b063d924e841c2ff487ba5cf60` |

## Publication

Published to PyPI from the `v1.0.1` tag by the `release` workflow (run
`48757725641`) using OIDC trusted publishing. No long-lived API token was used
or stored.

### Publish attestations are missing

`gh-action-pypi-publish` normally generates Sigstore attestations before
uploading. `rekor.sigstore.dev` returned HTTP 500 on
`POST /api/v1/log/entries` throughout the release window, which aborts the
action before any distribution is uploaded. After three failed retries the
workflow was changed to `attestations: false` so the release could ship.

Consequence: these files have no PyPI publish attestation. Their contents and
metadata are unaffected, and the SHA-256 checksums above are still authoritative
for integrity. Restore `attestations: true` in `release.yml` once Rekor is
healthy; the next release will carry attestations again.

Confirmed after publication:

| Check | Result |
| --- | --- |
| `pip install skale.ai==1.0.1` in a clean venv | installed |
| `importlib.metadata` `License-Expression` | `Apache-2.0` |
| PyPI JSON API `info.license_expression` | `Apache-2.0` |
| `skale --version` / `rw --version` | `skale.ai 1.0.1` |

## Compatibility

- `import skale` and `import research_workbench` behave as in 1.0.0.
- `skale` and `rw` CLI commands are unchanged. `skale --version` reports `1.0.1`.
- `.rwmodel` and `.rwcheckpoint` schemas, experiment and event schemas are
  unchanged, so archives written by 1.0.0 load without migration.
- `save_model` still accepts `Sequential` models only in the 1.0.x line.

## Limitations

- Relicensing does not retroactively change 1.0.0. Artifacts already published
  under MIT remain MIT; 1.0.1 and later are Apache-2.0.
- The licence covers the SKALE source code. It does not cover benchmark
  datasets, which carry their own terms, or the third-party projects in
  `ATTRIBUTION.md`.
- No benchmark score in this or any release certifies safety, alignment,
  security or general capability.
