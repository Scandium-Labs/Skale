# Pre-release documentation audit — SKALE 1.0.0

**Date:** 2026-12-11
**Candidate:** `ed41e35` plus audit fixes

## Entry point

| Requirement | Status |
| --- | --- |
| README states product, audience, install, quickstart, docs, limitations | present |
| Install command matches wheel metadata (`skale.ai`) | verified |
| Primary import (`import skale`) shown | verified |
| Compatibility (`research_workbench`, `rw`) explained | verified |
| Current release is 1.0.0 | verified |
| Supported Python versions | documented (3.11–3.13) |
| Optional extras match `pyproject.toml` | verified |
| License and attribution linked | `LICENSE`, `ATTRIBUTION.md` |

## Pages and structure

| Area | Location | Status |
| --- | --- | --- |
| Installation | `docs/installation.md` | corrected to `skale.ai`; `skale`/`rw` CLI |
| Quickstart | `docs/quickstart.md` | imports migrated to `skale` |
| Architecture | `docs/architecture/` | module map and benchmark lifecycle present |
| Evaluation | `docs/evaluation.md` | present |
| Benchmark protocols | `docs/benchmarks/` | overview, protocol, suites, adapters, results, reproducibility, interpretation |
| Serialization | `docs/serialization/` | format, security, compatibility |
| Extending | `docs/extending/` | estimator, layer, optimiser, metric, diagnostic, benchmark, visualiser, assistant provider |
| Reference/API | `docs/api/public_api.md`, `docs/api.md` | updated for 1.0 namespace |
| Security | `docs/security/pre-release-security-audit.md` | added |
| Release process | `docs/release-process.md` | tag-only publishing, verification |
| Release evidence | `docs/release-evidence/` | baseline, test matrix, security, docs, release 1.0.0 |

## Executed documentation checks

| Check | Result |
| --- | --- |
| `mkdocs build --strict` | passed |
| `python scripts/run_examples.py` | 18/18 examples completed |
| Benchmark suite example | exit 0, 60 executions |
| Adapter example | exit 0, all four adapter families |
| Wheel quickstart (external verifier) | passed from a temporary working directory |
| Sdist import/CLI smoke | passed |

## Naming consistency

- 33 current documentation pages were migrated from `research_workbench.*`
  imports to `skale.*`.
- Remaining `research_workbench` references are intentional: compatibility
  notes, migration tables, historical release evidence and audit records.
- No current page instructs users to install `ai-research-workbench` for the
  1.0.0 release.
- No current page claims 2.0.0.
- The intermediate 2.0.0 commit remains in Git history but is not a current
  release claim.

## Known documentation limitations

- `mkdocs build --strict` reports some historical pages (ADR files, old
  baselines) that are not in the navigation. This is informational, not a build
  failure.
- Material for MkDocs shows an end-of-life notice for 2027.
- No external independent reviewer has completed the documentation walkthrough
  yet. This remains a release-owner acceptance item.
- No automated external link checker was run; only the strict MkDocs build.
- Windows/macOS installation notes are not separately tested.

## Documentation release gate

The documentation is sufficient for release-candidate review. The release owner
should complete the external-reviewer checklist in the pre-release guide before
publication if independent usability evidence is required.
