# Pre-release security audit — SKALE 1.0.0

**Date:** 2026-12-11
**Candidate:** `ed41e35` plus audit fixes
**Scope:** model archives, adapters, credentials, path handling, dependencies,
licensing and distribution integrity.

This audit is scoped to the library's declared functionality. It does not
certify model safety, provider behaviour or dataset licensing.

## Summary

No release-blocking security defect was found.

| Area | Result |
| --- | --- |
| Secret scan | Clean (`python scripts/scan_secrets.py`) |
| Archive loading | Data-only, validated, bounded |
| Path traversal | Rejected by archive entry allow-list and path checks |
| Remote adapters | Explicit network opt-in; secrets redacted |
| Core dependency boundary | No optional SDK imported by `import skale` |
| License/attribution | Apache-2.0; `LICENSE` and `ATTRIBUTION.md` included in sdist |
| Dependency vulnerability scan | `pip-audit` clean in a core-only venv after upgrading `pip` |

## Model archives (`.rwmodel`, `.rwcheckpoint`)

Controls verified in code and tests:

- `np.load(..., allow_pickle=False)` only.
- Object arrays rejected after loading.
- Fixed entry allow-list; missing, duplicate, unexpected or traversal entries
  rejected.
- Compressed and total uncompressed size limits, plus entry-count limits.
- SHA-256 checksum over array data before model construction.
- Schema version, model type, parameter table, shape and dtype validation.
- Operation whitelist; no class paths or executable payloads.

Tests cover checksum corruption, unknown schema, unknown operation, missing
entry, path traversal, duplicate entry, size limits, dtype/shape mismatch and
unsupported model families.

Residual risks:

- Checksums are integrity checks, not signatures.
- A caller can lower size limits deliberately.
- Loading does not prove a model is semantically safe or well-behaved.

## Adapters and remote execution

- Remote adapters default to `allow_network=False` and refuse to execute.
- `allow_network=True` is explicit and required per adapter instance.
- Only the case-derived payload is sent; datasets are not transmitted
  implicitly.
- `secret` is excluded from `identity()`, descriptors and run provenance.
- Responses must be text or an explicit output mapping.
- Retries are bounded; transport failures normalise to `AdapterError`.
- Tests use fake transports; CI does not call real providers.

Residual risks:

- The caller's transport controls the actual network request and provider
  retention.
- Provider alias revisions may change without notice.
- No rate-limit scheduler or credential store is bundled.

## Secrets and privacy

- Repository secret scan is clean.
- `.env.example` uses placeholders; `.env` is ignored.
- Assistant context construction redacts secret-like fields (existing tests).
- Experiment manifests and reports do not include provider credentials by
  design; remote adapter identity records `<redacted>`.
- Benchmark case inputs and captured outputs are persisted in run artifacts.
  Users must keep sensitive data out of suites or use `capture_output=False`.
  This is documented.

## Path handling

- Archive entries are validated before extraction/reading.
- Model/report/checkpoint writers use caller-supplied destinations rather than
  paths read from archives.
- Report HTML escapes interpolated values (existing reporting tests).
- No arbitrary file read/write is performed by archive contents.

## Dependency and supply chain

- Core install: NumPy, SciPy, Pandas, Typer.
- Optional extras: visualization, dashboard, reference, dev, docs.
- Import isolation test confirms `import skale` does not load Matplotlib,
  Plotly, Streamlit, scikit-learn, PyTorch, Transformers or provider SDKs.
- No optional framework is a core dependency.
- `pip-audit` was run in a clean core-only environment. It initially reported
  advisories against the environment's `pip` itself; after upgrading `pip`, it
  reported **no known vulnerabilities**. A CI `dependency-audit` job was added.
  `skale-ai` is skipped until the first PyPI publication exists.

## License and attribution

- `LICENSE` is Apache-2.0.
- The project was relicensed from MIT to Apache-2.0 on 2026-12-11; the audit
  findings above are unaffected, since the relicensing changes no code.
- `ATTRIBUTION.md` records adapted ideas and their licences.
- No benchmark dataset is bundled with the 1.0.0 distribution.
- Third-party reference implementations are optional and tested separately.
- No external project is merged into SKALE.

## Release decision

The audited code is acceptable for release candidate review. Publication still
requires:

1. explicit release-owner approval;
2. confirmation that the tag-only workflow and PyPI project identity are correct;
3. optional dependency-vulnerability scanning if required by policy.

## Addendum — 2026-12-18 audit remediation

A later audit found additional issues around metric input validation, tie
handling, archive resource bounds, checkpoint optimizer state, provider
redirects, remote-adapter timeouts/redaction, non-atomic saves and checksum
scope. The remediation in the current unreleased changes:

- validates metric inputs and probability bounds, fixes tied-score
  `average_precision_score`, and computes ROC AUC in linear memory;
- raises on non-finite paired benchmark values by default and marks degenerate
  comparisons as undefined;
- adds `max_elements` and inner-header budgets to archive and checkpoint
  loading, rejects unexpected optimizer state keys, wraps parse/config failures
  in `ModelArchiveError`, and saves atomically;
- checksums all archive entries and supports `expected_sha256` pinning;
- refuses provider redirects and makes Ollama availability checks lazy;
- enforces RemoteAdapter timeouts, redacts endpoints, avoids retrying auth
  failures and adds retry backoff;
- adds regression tests for each issue and updates the serialization and
  security documentation. Embedded checksums remain integrity checks, not
  signatures.
