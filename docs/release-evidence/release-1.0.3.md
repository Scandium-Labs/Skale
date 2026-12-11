# Release 1.0.3 (skale.ai) — docs portal, wordmark and contributor surface

**Release date:** 2026-12-12
**Base:** 1.0.2 (`77e41c0`)
**Branch:** `main`

## Scope

1.0.3 closes the documentation and repository-presentation gaps. No public API,
runtime dependency, benchmark schema or numerical behaviour changed.

## Documentation portal

The docs were already built with MkDocs Material but had no deployment. They
now publish to GitHub Pages on every push to `main`:

- https://scandium-labs.github.io/Skale/

`mkdocs build --strict` is the gate, so broken links and missing nav targets
fail the build before deploy. `site_url` was unset, which left canonical links
and the sitemap without a host; both now carry the Pages URL.

Two navigation problems were fixed at the same time:

- The nav listed 40 internal release-evidence files. Those pages still build,
  but they are no longer presented as user documentation. The nav links to the
  changelog instead.
- `mkdocstrings[python]` now generates `docs/reference/` from the docstrings of
  benchmarking, adapters, evaluation, diagnostics and serialization. The
  curated `api.md` stays as the overview.
- ADR 001–010, an ADR index and the module map are now reachable in the nav.

The PyPI `Documentation` URL moved from the marketing page to the portal.

## README

The header now carries the SKALE wordmark. The supplied images were JPEGs with
a baked black background, which renders as a black rectangle on PyPI and on
GitHub in light mode. The glyph coverage was extracted as alpha and written as
transparent PNGs in both polarities:

| File | Use |
| --- | --- |
| `assets/skale-wordmark-dark.png` | README header, light backgrounds |
| `assets/skale-wordmark-light.png` | README header, dark backgrounds |
| `assets/skale-mark-{dark,light}.png` | Square mark |
| `assets/favicon.png` | Docs favicon |

The README uses `<picture>` with a `prefers-color-scheme` source. PyPI keeps
`<picture>` but drops `<source>`, so PyPI falls back to the dark wordmark on its
light background. That behaviour was checked with `readme_renderer`, the
renderer PyPI uses.

The README status tables no longer use emoji check marks, and the docs and
security pages use the same plain-word convention.

## Repository surface

- `CONTRIBUTING.md` with setup, the exact checks CI runs, and code conventions.
- `CODE_OF_CONDUCT.md`, GitHub issue forms and a pull request template.
- A docs workflow that deploys through OIDC with no stored token.
- Workflow actions moved to the current Node 24 majors. GitHub had been forcing
  the pinned versions onto Node 24 and annotating every run with a deprecation
  warning.

## Evidence

| Check | Result |
| --- | --- |
| `pytest` | 471 passed, 1 skipped |
| `ruff check` / `format --check` | clean |
| `mkdocs build --strict` | clean |
| `twine check` | passed |
| Docs deployment | `docs` workflow success on each push |
| Portal pages | `/`, `/installation/`, `/reference/`, `/architecture/decisions/` return 200 |
| External install from PyPI | `skale.ai==1.0.3`, `License-Expression: Apache-2.0` |
| Core install | NumPy, SciPy, Pandas, Typer and their dependencies only |
| CLI | `skale --help` exits 0 |
| PyPI publish attestations | generated and uploaded; `/integrity` returns 200 for both artifacts |

The macOS portability job on the first run of `c47b12c` was cancelled by GitHub
with `The job was not acquired by Runner of type hosted`. The job was rerun and
passed; no code change was involved.

### Artifacts

Checksums as published, read back from the PyPI JSON API.

| Artifact | SHA-256 |
| --- | --- |
| `skale_ai-1.0.3-py3-none-any.whl` | `e98cfcb4cf9b3c6adabb73fb0a9147e8a4d2ecf3bbcbc061e74db2796bef45fc` |
| `skale_ai-1.0.3.tar.gz` | `1957c87f1348996aa10ac5d0612840363052e0f0186c289a78d7aede8f0c3986` |

## Changes not made

- The source tree stays at `src/research_workbench/`. Renaming it to
  `src/skale/` changes `__module__` values, and those module paths are recorded
  in benchmark evidence (the model identity string). That would make runs from
  before and after the rename incomparable, so it belongs in a major release
  with a migration note.
- The distribution name stays `skale.ai`. It cannot be changed without a new
  PyPI name and a deprecation window.

## Limitations

- PyPI release metadata is immutable. The README wordmark, the corrected
  `Documentation` URL and the 1.0.3 version line reach the PyPI project page
  only with this upload.
- The docs portal is a project site under `/Skale/`; it is not served from a
  custom domain.
- No benchmark score certifies safety, alignment, security or general
  capability.
