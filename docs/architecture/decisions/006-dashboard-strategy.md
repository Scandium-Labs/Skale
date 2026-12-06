# ADR 006 — Dashboard strategy

## Status

Accepted.

## Decision

The Python library is the product. The dashboard is an optional interface built
on stable service functions.

- Framework: Streamlit initially, as an optional `dashboard` extra.
- The UI must not import tensor internals, metrics implementations or the
  trainer directly. It calls a facade (`app/services/workbench_facade.py`).
- The core package must import and test without Streamlit installed.
- Every page must work with AI disabled.
- Long-running training must be keyed by a run ID so Streamlit reruns do not
  start duplicate jobs.

## Consequence

Phase 8 starts only after Milestones 0–2 (baseline, hardening, observability)
pass. Streamlit is not added to core dependencies.
