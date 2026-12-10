# Security policy

SKALE is a research library for benchmarking and evaluation. It is not a
certification or assurance system.

## Supported versions

Security fixes are provided for the current 1.x release line. Pre-release
snapshots and forks are not supported.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Contact the
maintainers at Scandium Labs through the repository's private security advisory
channel and include:

- affected version and commit;
- a minimal reproduction;
- impact and affected interface;
- whether untrusted archives, datasets or model providers are involved.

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

- Model archives are treated as untrusted input and loaded data-only
  (`allow_pickle=False`).
- Remote adapters require explicit `allow_network=True`.
- Core imports do not require network access or provider SDKs.
- Checksums detect corruption; they are not signatures.
- Reports and model cards record evidence; they do not certify models.

See `docs/serialization/security.md` and `docs/security/pre-release-security-audit.md`.
