# Release evidence — 0.5.0

Date: 2026-12-06  
Branch: `feat/research-lab-dashboard`  
Baseline: `26088e9` (0.4.0, 262 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **270 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| `python -m compileall -q src app` | clean |
| Secret scan | clean |
| Quickstart | completed |
| Wheel + sdist | built |
| Clean venv install | 0.5.0 import, training and benchmark stats |
| Optional packages absent | Streamlit, Matplotlib, Plotly, Torch, sklearn |

## Statistical comparison

`BenchmarkResults.statistical_compare(baseline_model, metrics=...)` returns
`StatisticalComparison` objects containing `ModelComparison` rows:

- paired mean difference;
- 95% bootstrap interval;
- paired t-test p-value;
- effect size `d_z`;
- Holm-adjusted p-value;
- significance at the declared alpha.

Pairing is by seed. At least two shared seeds are required. Comparisons are
corrected within a metric, not across unrelated metrics.

## Timing and protocol

- `timing_summary()` reports mean, median and p95 for train/predict and mean peak
  memory.
- The report text shows median and p95.
- Protocol records train/test dataset hashes, metric callable names, split sizes,
  seed/repetitions/warm-up and an environment snapshot.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/unit/test_benchmark_statistics.py` | 8 |
| **Total suite** | **270** |

## Known limitations

- Few repetitions produce wide intervals and unstable p-values.
- Holm correction is per metric; cross-metric pooling is intentionally not done.
- Statistical significance is not practical importance.
- Randomised bootstrap intervals depend on the recorded seed.
- No permutation test, Bayesian comparison or equivalence test yet.


## Build artifacts

```text
dist/ai_research_workbench-0.5.0-py3-none-any.whl   166 KB
dist/ai_research_workbench-0.5.0.tar.gz             123 KB
```

Clean environment check:

```text
version: 0.5.0
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
stats: 3 pairs, significant: False
timing keys: n_runs, peak_memory_mb, predict_mean_ms, predict_median_ms,
             predict_p95_ms, train_mean_ms, train_median_ms, train_p95_ms
protocol: train/test hashes recorded, environment snapshot present
```
