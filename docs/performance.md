# Performance notes

Performance is secondary to correctness and observability. These notes record
known costs and the measurements that motivated the 0.8.0 changes.

For the 1.10.0 measurement protocol and results see:

- [Benchmark methodology](performance/benchmark-methodology.md)
- [Profiling workflow](performance/profiling.md)
- [Results — 1.10.0](performance/results-1.10.md)


## K-means distance computation

Before 0.8.0, Lloyd's algorithm allocated an `(n_samples, n_clusters, n_features)`
temporary for every assignment step. The updated implementation uses

$$
\|x-c\|^2 = \|x\|^2 + \|c\|^2 - 2x\cdot c
$$

so memory is `O(n_samples × n_clusters)` for the distance matrix plus the input.

A synthetic run (2000 samples, 10 features, 5 clusters, 3 restarts) completes in
roughly 10–20 ms on the development machine. Numbers are machine-dependent.

Correctness is protected by a test comparing the fast path with brute-force
pairwise distances.

## Convolution and pooling

`Conv2D` and `MaxPool2D` use explicit Python loops. They are correctness-first
teaching implementations. Expect them to be slow on large images and deep
networks; use a dedicated framework for production-scale convolution.

## Tensor engine

The NumPy engine materialises intermediate arrays as needed for autograd. It does
not attempt memory pooling, in-place fusion or graph pruning. Training small
models is fast; large models are outside its intended scope.

## Recording overhead

`RecordingPolicy` defaults to no snapshots. Activation/weight/gradient capture is
opt-in and byte-bounded. Enabling per-epoch activations on a large network will
increase runtime and memory.

## Measuring locally

```bash
python scripts/benchmark_performance.py
```

The script reports K-means fit, dense forward/backward and a small convolution.
It is a smoke measurement, not a CI threshold: timing is sensitive to machine
load, BLAS versions and thread counts.

## Performance policy

1. Correctness and finite-difference tests come first.
2. Avoid new `O(n²d)` temporaries where an identity gives `O(nk)`.
3. Keep expensive instrumentation opt-in.
4. Do not add CI timing thresholds until the environment is pinned.
5. Document algorithms that are deliberately slow for clarity.
