# Reference benchmarks

These scripts are reproducible comparisons, not leaderboard claims. Each run
records the package version, Python and dependency versions, dataset identity,
seed, split strategy, repetitions, metrics and limitations.

A benchmark report is only comparable when the protocol matches. Do not compare
numbers produced with different split strategies, repetition counts or package
versions.

## Requirements

Install the reference extra:

```bash
python -m pip install -e ".[reference]"
```

## Available benchmarks

| Script | Comparison | Protocol |
| --- | --- | --- |
| `classification/logistic_regression.py` | SKALE vs scikit-learn logistic regression | resampled train/test splits, paired seeds |

## Run

```bash
python benchmarks/classification/logistic_regression.py \
    --repetitions 20 \
    --seed 42 \
    --output benchmarks/results/logistic-regression
```

The script writes `report.md` and `results.json`. Results are not committed; the
point is that a reader can rerun the same command and inspect the same protocol.

## Reporting rules

- Report numerical correctness, performance and generalization separately.
- State the metric definitions and input conventions.
- Include confidence intervals and effect sizes where comparisons are made.
- State that benchmark scores do not certify safety, alignment or general capability.
- Never tune on the test split.
