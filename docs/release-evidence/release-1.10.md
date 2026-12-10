# Release 1.10.0 — Profiling and targeted performance

**Release date:** 2026-12-10
**Base:** 1.9.0 (`4ee48d2`)
**Branch:** `feat/skale-branding` (performance work)

## Scope

1.10.0 is a measurement-driven performance release. No public API was renamed and
no new runtime dependency was added. The readable NumPy reference implementations
remain the correctness baseline.

## Deliverables

| Artifact | Purpose |
| --- | --- |
| `scripts/benchmark_performance.py` | Repeatable workload timings with environment header |
| `scripts/profile_training.py` | `cProfile` attribution for a training run |
| `scripts/profile_memory.py` | `tracemalloc` peak for training with snapshots |
| `docs/performance/benchmark-methodology.md` | Measurement protocol and limitations |
| `docs/performance/profiling.md` | Profiling workflow |
| `docs/performance/results-1.10.md` | Measured before/after results |
| `tests/numerical/test_tree_split_equivalence.py` | Fast/reference split equivalence |

## Selected optimisation

Decision: the CART split search in `DecisionTreeClassifier` recomputed impurity by
rescanning labels at every candidate threshold, giving `O(n²·k)` work per feature.
It now uses cumulative one-hot class counts, giving `O(n·k)` per feature.

Reference preserved: the regression test compares the optimised split with a
brute-force scan for both Gini and entropy criteria.

## Measured result

Environment: Linux x86_64, Python 3.13.9, NumPy 2.5.3. Workload: 600 samples,
8 features, 3 classes, max depth 5.

| Path | Time |
| --- | ---: |
| Slow reference split scan | 248.6 ms |
| Optimised split scan | 58.1 ms |

This is a single-machine measurement, not a universal speed claim. The same
feature and threshold were selected by both paths on the recorded workload.

## Verification

- `pytest tests/numerical/test_tree_split_equivalence.py` — passes.
- Full suite run before tagging.
- No change to metric semantics, split definitions or randomness.
- Core install still excludes visualization/neural-reference extras.

## Known limitations

- Timings are machine-dependent and not enforced as CI thresholds.
- `tracemalloc` does not account for all native NumPy/BLAS allocations.
- Conv2D, attention and recurrent layers remain correctness-first Python loops.
- No GPU or distributed backend was added.
