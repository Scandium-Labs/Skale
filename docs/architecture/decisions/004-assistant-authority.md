# ADR 004 — Assistant authority

## Status

Accepted.

## Decision

The AI assistant is **read-only and advisory**.

It may:

- explain recorded metrics and diagnostics;
- answer concept questions;
- summarise model architecture and training history;
- propose experiment configurations as validated, explicit proposals.

It may not:

- execute training or shell commands;
- mutate model parameters, optimiser state or experiment records;
- read arbitrary files or datasets;
- claim a proposal succeeded before a new run is measured;
- invent metrics, significance or causal conclusions.

## Enforcement

1. The assistant receives only context built by `assistant.context` from recorded
   evidence.
2. Proposal functions return dictionaries with `approval_required: true` and
   `status: "proposed"`.
3. Provider prompts contain explicit grounding rules.
4. Provider failures fall back to the offline library rather than escalating
   authority.
5. The assistant package does not import the trainer.

## Consequence

The UI must show a review step for proposals. No future UI change may add an
"apply automatically" path without superseding this ADR.
