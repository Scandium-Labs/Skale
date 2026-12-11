# Results — 1.10.0

!!! note "Historical artifact"
    This page records measurements from 1.10.0. It is not current performance
    data and is kept for provenance only.

Measured on Linux 7.0.0-42-generic x86_64, Python 3.13.9, NumPy 2.5.3.

## Decision-tree split search

The classification tree previously evaluated impurity by rescanning labels at
every candidate split. It now uses cumulative class counts, reducing the split
scan from O(n²·k) to O(n·k) per feature.

Workload: 600 samples, 8 features, 3 classes, depth 5 tree.

| Path | Time |
| --- | ---: |
| Slow reference scan | 248.6 ms |
| Optimised scan | 58.1 ms |
| Speedup | ~4.3× |

The fast and slow scans chose the same feature and threshold on this workload.
`tests/numerical/test_tree_split_equivalence.py` compares them for Gini and
entropy.

## Other smoke timings

| Workload | Time |
| --- | ---: |
| KMeans 2000×10, k=5, 3 restarts | 15.8 ms |
| Dense 256×64→128 forward | 0.7 ms |
| Dense forward+backward | 2.4 ms |
| Conv2D 2×1×16×16→4, forward | 15.0 ms |
| Conv2D forward+backward | 39.9 ms |
| Attention 8×20×16, 4 heads | 3.7 ms |
| GRU 8×20×16 forward | 4.9 ms |

These are smoke measurements, not universal performance claims.
