# ADR 010 — Paired statistical benchmark comparisons

## Status

Accepted (0.5.0).

## Context

Mean and standard deviation alone invite overconfident rankings from a handful of
runs. Benchmark reports also lacked confidence intervals, effect sizes and any
control for multiple model comparisons.

## Decision

1. Benchmarks compare models **paired by seed**, because the runner uses the same
   seed schedule for every model.
2. Each candidate reports:
   - mean paired difference;
   - bootstrap percentile interval;
   - paired t-test p-value;
   - paired effect size `d_z`;
   - Holm–Bonferroni adjusted p-value within each metric.
3. At least two paired runs are required.
4. Test data is never used for model selection.
5. Timing reports the median and p95 as well as the mean.
6. Reports state that statistical significance is not practical importance.

## Consequences

- Few repetitions produce wide intervals; the library does not hide this.
- Comparisons across metrics are not pooled; correction is per metric.
- Incomparable datasets or splits remain a warning, not a silently repaired
  comparison.
- Future work may add permutation tests or nested cross-validation, but only with
  explicit assumptions.

## Amendment (1.1.0)

The interval method and correction family have been revised:

- paired t intervals replace percentile bootstrap intervals below 30 pairs,
  where the bootstrap is poorly calibrated; larger samples use BCa bootstrap;
- resampled and k-fold protocols apply the Nadeau–Bengio corrected variance;
- Holm correction defaults to the full metric × candidate family, with
  `family="metric"` available for the original per-metric behaviour;
- fixed, resampled and k-fold splits are explicit; fixed-split results state
  that intervals describe seed variance only;
- duplicate seeds are rejected and zero-variance comparisons are flagged as
  uninformative.
