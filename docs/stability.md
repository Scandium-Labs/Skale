# Stability policy — 1.x

1.0.0 marks the public Python contracts as stable. It does **not** claim that the
library is a production-scale training framework.

## What 1.0 means

- Documented public imports will not be removed or renamed without a major
  version bump.
- Result schemas (`EvaluationResult`, `DiagnosticResult`, `Experiment` manifest,
  events, snapshots) are versioned. Unsupported versions fail explicitly.
- The core workflow — data, model, training, events, evaluation, diagnostics,
  experiments, reports — is usable from Python without the dashboard or an AI
  provider.
- Behaviour changes that alter results (metric definitions, optimiser defaults,
  threshold defaults) are documented in the changelog.

## Stability tiers

| Tier | Meaning |
| --- | --- |
| **stable** | Part of the 1.0 contract. Breaking changes require a major release. |
| **experimental** | Usable, but may change in a minor release. Pin the version. |
| **internal** | Implementation detail; no compatibility promise. |
| **deprecated** | Kept for compatibility; removal is announced. |

The authoritative list is [api/public_api.md](api/public_api.md).

## Stable core

- `math_engine`: numerical calculus, linear algebra, probability, statistics,
  optimisation and stability helpers.
- `data`: `Dataset`, splits, scalers, synthetic generators, validation.
- `models`: linear/logistic regression, k-means, PCA, KNN, Gaussian NB, decision
  trees, random forests.
- `neural_networks`: `Tensor`, `Parameter`, `Module`, `Sequential`, layers,
  activations, losses, initialisers, optimisers, target-shape policy.
- `training`: `Trainer`, `History`, callbacks, checkpoints, event stream,
  recording policy and snapshots (schema v1).
- `evaluation`: metric functions, typed `EvaluationResult`, evaluators,
  calibration.
- `diagnostics`: deterministic rules, `DiagnosticResult`, thresholds,
  limitations and recommendations.
- `experiments`: `Experiment`, manifests, split manifests, registry, artifacts,
  reproducibility helpers.
- `benchmarking`: protocol, repeated-seed runner, paired statistics and reports.
- `reporting`: Markdown, HTML, JSON.

## Experimental surfaces

- Optional AI provider adapters and assistant context construction.
- Interactive visualisation convenience functions may gain new backends; existing
  documented functions keep their return types.
- `neural_networks.graph_description`/`topological_order` inspection helpers.
- `ablation_grid` convenience helper.
- Dashboard (`app/`) is a demonstration client, not a stable package API.

## Internal surfaces

- `Tensor._prev` / `_backward` graph internals.
- SQLite table definitions and migration internals.
- `visualization._deps`.
- Provider transport details.
- Private helper functions not exported from a package `__init__`.

## Versioning

- **Major:** breaking public API or result-schema changes.
- **Minor:** additive features; experimental APIs may change.
- **Patch:** bug fixes and compatible corrections.

From 1.0 onward, deprecations remain functional for at least one minor release
and are listed in `CHANGELOG.md` and `docs/compatibility.md`. Pre-rename
`research_workbench` 1.10–1.13 history is documented separately in
`docs/compatibility.md`.

## Reproducibility

Seeds, dataset hashes, split manifests, package versions and environment
snapshots are recorded. Bitwise reproduction across hardware, BLAS versions,
thread counts or GPU kernels is not guaranteed.

## Non-goals

- Production distributed training.
- A replacement for PyTorch or scikit-learn.
- Autonomous AI changes to models or experiments.
- Bit-for-bit reproducibility across all platforms.

## Compatibility and deprecation policy

From 1.0 the primary distribution is `skale.ai`, the primary import namespace is
`skale`, and the primary CLI is `skale`. The 1.x distribution
`ai-research-workbench`, the `research_workbench` namespace and the `rw` command
remain available as compatibility shims.

- **Stable APIs** receive no breaking change in a minor release.
- **Experimental APIs** may change in a minor release; pin the version if you
  depend on them.
- **Deprecation:** a deprecated public symbol remains functional for at least one
  minor release, is documented in `CHANGELOG.md` and `docs/compatibility.md`, and
  emits guidance where practical.
- **Removal:** only in a major release, with a migration note.
- **Serialization:** archive schemas are versioned; unsupported future versions
  fail explicitly. Never reinterpret parameter layouts silently.
- **Metrics and splits:** semantic changes to metric definitions, split
  behaviour or optimiser defaults are treated as behaviour changes and documented
  even when signatures are unchanged.

## Supported environments

### Python

- Linux full suite: Python 3.11, 3.12, 3.13 and 3.14.
- Minimum dependency versions are tested separately on Python 3.11.
- Python 3.15 is a non-blocking preview: core unit tests run, but it is not yet
  a supported interpreter until the full suite passes.

### Operating systems

- **Linux:** full test suite, numerical tests, integration tests, optional-extras
  matrix and minimum dependency versions.
- **Windows:** unit, API and integration smoke tests, CLI verification and the
  quickstart.
- **macOS:** unit, API and integration smoke tests, CLI verification and the
  quickstart.

Core dependencies: NumPy, SciPy, Pandas, Typer. Optional extras:
`visualization`, `dashboard`, `reference`, `dev`, `all`.

Platform support beyond these tested configurations is not guaranteed.

## 1.0 migration

- Install with `pip install skale.ai`; `import skale` is the primary namespace.
- `import research_workbench` continues to resolve to the same modules.
- `skale` and `rw` invoke the same CLI.
- No result, experiment or serialization schema was renamed.
- Adapters and benchmark suites added in 1.0 are additive.
