# ADR 003 — Experiment schema

## Status

Accepted.

## Required metadata

Every recorded experiment stores:

| Field | Purpose |
| --- | --- |
| `id` | stable identifier |
| `name`, `description` | human context |
| `created_at`, `status` | lifecycle |
| `seed` | randomness control |
| `config` | model/optimiser/data configuration |
| `dataset_name`, `dataset_hash` | data identity |
| `model_summary` | architecture and parameter count |
| `metrics` | measured evaluation results |
| `history` | loss/metric/norm curves |
| `diagnostics` | findings and recommendations |
| `environment` | Python, libraries, platform, CUDA availability |
| `code_version` | git commit if available |
| `notes` | run-specific limitations |

## Rules

1. Metrics are measured values, never AI-generated estimates.
2. Dataset hashes cover values, shape and dtype — not provenance.
3. The schema is additive: new optional fields may be introduced.
4. A seed is necessary but not sufficient for reproducibility; the environment
   snapshot and determinism caveats are recorded with it.
5. Status transitions are `running → completed | failed | stopped`. A failed run
   must not be presented as successful.
6. Large arrays are file artifacts referenced by checksum, not SQLite BLOBs.
