# Benchmark reproducibility

Reproducibility depends on the whole run: the data, the split, the seed and the environment as well as the model.

## Recorded by `run_suite`

- suite id, version and hash;
- protocol id, version and hash;
- case ids and inputs/targets in the manifest;
- model descriptor and adapter identity;
- base random state and repetition count;
- per-case repetition index and derived seed passed to adapters;
- SKALE, Python, platform, NumPy and SciPy versions;
- timing and per-case durations;
- errors and exclusions.

## Determinism boundary

`run_suite` records the seed it passes to an adapter but cannot force a model to
be deterministic. A remote provider, a GPU kernel or a stochastic generation
setting may vary between calls.

Record the model revision whenever possible. For provider aliases that can
change, record the request date and any revision metadata the provider returns,
and state when the exact revision is unknown.

## Repetition semantics

For repetition `r`, the runner uses `random_state + r` as the seed passed to an
adapter. Default estimator adapters receive no seed and must be configured by the
caller. The repetition index is preserved on every case result.

## Artifact integrity

`SuiteRun.save()` writes `manifest.json`, `cases.jsonl` and `checksums.json`.
`load_run()` verifies the SHA-256 of both files before parsing. This detects
accidental corruption, not malicious rewriting of both data and checksum.

## What to record outside the run

- dataset license and source;
- any download step and its hash;
- the exact command or configuration used;
- hardware details that affect timing;
- known differences from a previous version.

## Current limits

- No statistical confidence intervals in 1.13.0; aggregate std is descriptive.
- No between-repetition variance decomposition.
- No automatic dataset download.
- `timeout_seconds` is metadata, not enforcement.
- Case weights are recorded but aggregation is unweighted.

These are explicit scope boundaries, not implied guarantees.
