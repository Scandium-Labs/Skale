# Profiling

## Python attribution

```bash
python scripts/profile_training.py
```

`cProfile` shows cumulative Python and NumPy wrapper calls. It does not attribute
time spent inside BLAS kernels accurately.

## Python allocations

```bash
python scripts/profile_memory.py
```

`tracemalloc` reports Python-tracked allocations. It is not a complete process
RSS measurement and may undercount native buffers.

## Workflow

1. Define workload and correctness check.
2. Measure baseline more than once.
3. Profile.
4. Change one hotspot.
5. Run equivalence tests.
6. Re-measure under the same conditions.
7. Record latency/memory and limitations.
8. Revert changes with negligible benefit.
