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
| `regression/linear_regression.py` | SKALE vs scikit-learn linear regression | resampled train/test splits, paired seeds |
| `clustering/kmeans.py` | SKALE vs scikit-learn k-means | full-dataset clustering, repeated seeds |
| `neural_networks/mlp_training.py` | SKALE MLP vs scikit-learn MLP | resampled splits, paired seeds |
| `robustness/noise_and_missing.py` | accuracy under Gaussian noise and missing values | deterministic split, repeated perturbation seeds |
| `interpretability/attribution.py` | permutation importance and Integrated Gradients | trained MLP sanity check with completeness error |
| `optimization/optimizers.py` | SKALE optimizers on analytic objectives | fixed initial point, iteration budget |
| `statistical_validation/coverage.py` | interval coverage and Holm family-wise error | null simulation |

## Run

```bash
python benchmarks/classification/logistic_regression.py \
    --repetitions 20 \
    --seed 42 \
    --output benchmarks/results/logistic-regression

python benchmarks/regression/linear_regression.py \
    --repetitions 20 \
    --seed 42 \
    --output benchmarks/results/linear-regression

python benchmarks/clustering/kmeans.py \
    --repetitions 20 \
    --seed 42 \
    --output benchmarks/results/kmeans

python benchmarks/neural_networks/mlp_training.py \
    --repetitions 10 \
    --seed 42 \
    --output benchmarks/results/mlp

python benchmarks/robustness/noise_and_missing.py \
    --repeats 10 \
    --output benchmarks/results/robustness

python benchmarks/interpretability/attribution.py \
    --epochs 80 \
    --repeats 5 \
    --output benchmarks/results/interpretability

python benchmarks/optimization/optimizers.py \
    --iterations 500 \
    --output benchmarks/results/optimizers

python benchmarks/statistical_validation/coverage.py \
    --simulations 300 \
    --output benchmarks/results/statistics
```

The scripts write `report.md` and `results.json`. Results are not committed; the
point is that a reader can rerun the same command and inspect the same protocol.

## Reporting rules

- Report numerical correctness, performance and generalization separately.
- State the metric definitions and input conventions.
- Include confidence intervals and effect sizes where comparisons are made.
- State that benchmark scores do not certify safety, alignment or general capability.
- Never tune on the test split.
