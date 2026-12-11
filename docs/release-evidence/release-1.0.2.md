# Release 1.0.2 (skale.ai) — metadata, trust surface and prose

**Release date:** 2026-12-11
**Base:** 1.0.1 (`bdf8e38`)
**Branch:** `main`

## Scope

1.0.2 closes the metadata-level findings from the remediation review. No public
API, behaviour, dependency or schema changed.

## Metadata

| Field | 1.0.1 | 1.0.2 |
| --- | --- | --- |
| `Documentation` URL | GitHub README anchor | product docs page |
| `Repository`, `Changelog`, `Bug Tracker`, `Security` | absent | present |
| Author email | absent | `team@scandium-labs.com` |
| Maintainer email | absent | `team@scandium-labs.com` |
| Test count on the site | 465 (stale) | 471 |

`docs_url` and `bugtrack_url` were both empty on PyPI because those keys were
missing from `project.urls`. PyPI derives them from `Documentation` and
`Bug Tracker`.

## Drift guard

`tests/public_api/test_release_metadata.py` asserts that the license is the
PEP 639 SPDX string `Apache-2.0`, that `LICENSE` contains the Apache-2.0 text,
that no deprecated `License ::` classifier exists, that the version in
`pyproject.toml` matches `_version.py` and the installed distribution, and that
the project URLs are populated. A licence mismatch between the package and any
surface is now a test failure.

## Trust surface

- README: CI badge linked to the workflow, PyPI and licence badges, and a
  disclaimer that this SKALE is not SKALE Network.
- `SECURITY.md`: supported-versions table, GitHub private advisory link, email
  fallback, and a response expectation.
- Site and README: the name disclaimer also appears in the footer of the three
  product pages.

## Prose

The README, the docs intros and the product pages were rewritten to remove AI
writing patterns: "not just X, but Y" contrasts, slogan-style principle lists,
one-line closers, em-dash connectors and bold labels that carried no
information. Code blocks, commands, paths, links and technical claims are
unchanged.

## Evidence

| Check | Result |
| --- | --- |
| `pytest` | 471 passed, 1 skipped |
| `ruff check` / `format --check` | clean |
| `mkdocs build --strict` | clean |
| `twine check` | passed |
| External install of the built wheel | metadata and runtime 1.0.2 |

## Changes not made

- The source tree stays at `src/research_workbench/`. Renaming it to
  `src/skale/` changes `__module__` values, and those module paths are recorded
  in benchmark evidence (the model identity string). That would make runs from
  before and after the rename incomparable, so it belongs in a major release
  with a migration note.
- The distribution name stays `skale.ai`. It cannot be changed without a new
  PyPI name and a deprecation window.

## Limitations

- PyPI release metadata is immutable, so 1.0.2 is the first upload that shows
  the corrected URLs and contact addresses.
- No benchmark score certifies safety, alignment, security or general
  capability.
