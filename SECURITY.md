# Security policy

SKALE is a research library for benchmarking and evaluation. It is not a
certification or assurance system.

## Supported versions

Security fixes are published for the latest supported 1.x minor release. Users
should upgrade to the latest patch release; older minor releases do not receive
independent security backports.

| Version | Supported | Notes |
| --- | --- | --- |
| 1.1.x | Yes | Current stable line; receives security fixes |
| 1.0.x | Upgrade to 1.1.x | Earlier stable line; no further backports |
| < 1.0 | No | Pre-release snapshots, unsupported |

Pre-release snapshots, forks and modified distributions are not supported.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Report it privately at
<https://github.com/Scandium-Labs/Skale/security/advisories/new> (GitHub private
vulnerability reporting), or email `team@scandium-labs.com` if you cannot use
GitHub. Include:

- affected version and commit;
- a minimal reproduction;
- impact and affected interface;
- whether untrusted archives, datasets or model providers are involved.

We aim to acknowledge a report within five business days and to agree a
disclosure timeline with you before publishing details. Credit is given in the
advisory unless you prefer otherwise.

## In scope

- model archive loading and path handling (`.rwmodel`, `.rwcheckpoint`);
- unsafe deserialization or code execution;
- credential leakage in manifests, reports, logs or provider context;
- path traversal in artifact or report output;
- remote adapter network opt-in and payload handling;
- dependency and packaging integrity.

## Out of scope

- model quality, safety, alignment or capability claims;
- prompt-injection behaviour of third-party models;
- vulnerabilities in optional frameworks or provider services;
- denial of service caused by a caller deliberately lowering archive size limits.

## Security boundaries

- Model archives and checkpoints are treated as untrusted input and loaded
  data-only (`allow_pickle=False`), with outer/inner size limits, a declared
  parameter-element budget, checksums and optional `expected_sha256` pinning.
- Embedded checksums are integrity checks, not signatures. An attacker who
  rewrites the whole archive can recompute them; use `expected_sha256` or an
  external signature when provenance matters.
- Remote adapters require explicit `allow_network=True`.
- Core imports do not require network access or provider SDKs.
- Assistant providers refuse redirects, restrict URLs to HTTPS or loopback HTTP,
  bound response sizes and never forward API keys to another origin.
- `RemoteAdapter` requires explicit network opt-in, enforces the transport
  timeout, redacts endpoint credentials/queries from recorded provenance and
  retries only transient failures with backoff.
- Reports and model cards record evidence; they do not certify models.
- PyPI release artifacts include Sigstore build attestations proving build origin; see `docs/release-process.md` for external `sigstore` and `cosign` verification steps.

See `docs/serialization/security.md` and `docs/security/pre-release-security-audit.md`.
