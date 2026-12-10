# Benchmark methodology

All timings are machine-dependent. Report them with the environment and workload.

## Recorded metadata

- commit, Python, platform
- NumPy/SciPy versions
- input shape and dtype
- model/algorithm parameters
- warm-up count and repetition count
- median and dispersion (or single-run status)
- peak-memory method
- correctness check

## Workloads

`scripts/benchmark_performance.py` covers K-means, Dense forward/backward,
Conv2D, decision-tree split search, attention and GRU. `scripts/profile_training.py`
uses cProfile; `scripts/profile_memory.py` uses tracemalloc.

## Rules

- Do not compare times across different machines as a speedup claim.
- Use repeated runs; a single timing is a smoke test.
- Preserve a correctness reference for optimised paths.
- Do not hide changes in numerical precision or stochastic behaviour.
- `tracemalloc` does not capture all native NumPy allocations.
