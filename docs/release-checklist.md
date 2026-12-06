# Release checklist — 1.1.0 (Read-Only Assistant Context)

## Gate A — Installability

- [x] Base wheel installs without optional packages.
- [x] Core imports make no network calls.
- [x] Optional provider adapters remain separate.

## Gate B — Context contract

- [x] Requests select only supported fields.
- [x] Unknown fields fail clearly.
- [x] Raw datasets and weights are excluded.
- [x] Sensitive keys are redacted.
- [x] `max_chars` and truncation metadata are enforced.
- [x] Evidence references and provenance are present.
- [x] Context is deterministic for identical records.

## Gate C — Structured output

- [x] Unknown keys are rejected.
- [x] Missing/wrong-typed fields are rejected.
- [x] Invalid proposals and test-split selection are rejected.
- [x] Malformed provider JSON raises `AssistantResponseError`.
- [x] Provider failures remain `ProviderError`.
- [x] Offline mode returns validated structured explanations.

## Gate D — Authority boundary

- [x] Assistant cannot execute code or run training.
- [x] Proposals require explicit approval.
- [x] No experiment is mutated by explanation or review.
- [x] No external transmission without provider configuration.

## Gate E — Verification

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Offline context example executes.
- [x] Wheel and sdist build.
- [x] Changelog and release evidence recorded.
