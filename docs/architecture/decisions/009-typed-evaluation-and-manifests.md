# ADR 009 — Typed evaluation results and experiment manifests

## Status

Accepted (0.4.0).

## Context

Metrics returned as bare floats or unlabelled dictionaries made it too easy to
mix validation and test values, or to omit the split and task from a report.
Experiments recorded metrics but not a structured manifest, split manifest or
artifact list.

## Decision

1. Evaluation produces `EvaluationResult`, containing `MetricRecord` objects.
   Every record carries split, task, direction, sample count and notes.
2. A result rejects metrics whose split differs from the result split.
3. Experiments expose `to_manifest()` with code, environment, data, training,
   evaluation, diagnostics and artifact sections.
4. `split_manifest()` records per-split size, feature count, content hash and
   class counts (for discrete targets).
5. Artifacts are checksummed; `verify_artifact()` re-hashes on demand.
6. The SQLite registry records a schema version and rejects future versions.

## Consequences

- Dashboards, reports and assistants can consume one structured result rather
  than re-deriving context.
- Legacy `metrics` dictionaries remain for compatibility but are no longer the
  richest representation.
- Schema changes require explicit versioning and migration evidence.
