# Numerical validation

SKALE's numerical claims are backed by executable tests. This page records what
is verified, how it is verified and what the evidence does not establish.

Numerical validation is not a proof of general correctness. It is a set of
independent checks against finite differences, hand-calculated updates,
scikit-learn definitions and simulation-based statistical properties.

## Methods

| Method | Used for | Limitation |
| --- | --- | --- |
| Central finite differences | Tensor operations, layers and losses | Truncation and round-off set the tolerance |
| Hand-calculated updates | Optimizer equations and state | Covers the tested gradient sequences, not every schedule |
| scikit-learn references | Metric definitions and selected estimators | Conventions must match; tolerances are explicit |
| Simulation | Confidence-interval coverage and family-wise error | Monte Carlo error remains |
| Round-trip and hostile-input tests | Serialization and archives | Not a formal security proof |

## What is covered

| Area | Evidence |
| --- | --- |
| Autodiff | Broadcasting, batched matmul, reductions, stack/indexing and `no_grad` gradients |
| Dense and normalisation | Dense, LayerNorm and BatchNorm1d input/parameter gradients |
| Convolution and pooling | Conv2D finite-difference gradients, output shapes and MaxPool2D routing |
| Attention and transformers | Scaled dot-product and multi-head gradients, causal masks and encoder/decoder blocks |
| Recurrent layers | RNN/GRU/LSTM shapes, final-state handling, determinism and finite-difference gradients |
| Losses | BCE-with-logits, cross-entropy, MSE and numerical stability |
| Optimizers | SGD, Momentum, AdaGrad, RMSProp, Adam and AdamW against hand-calculated multi-step updates |
| Classification metrics | Accuracy, precision, recall, F1, balanced accuracy, MCC, kappa, specificity, average precision and Brier score |
| Regression metrics | MAE, MSE, RMSE, R², explained variance, median absolute error and MAPE |
| Clustering metrics | Silhouette, Davies–Bouldin, Calinski–Harabasz, ARI and NMI |
| Benchmark statistics | Paired intervals, Holm correction, coverage and type-I error simulations |
| Diagnostics | Positive, negative and insufficient-evidence rule cases |
| Serialization | Round-trip equality, dtype/shape checks, nested archive bombs and checksum failures |

## Recent corrections

- `average_precision_score` now evaluates one point per distinct score threshold,
  so tied scores are order-independent and match scikit-learn.
- Classification, regression and calibration metrics reject NaN/infinity and
  probabilities outside `[0, 1]`; undefined ratios warn and accept
  `zero_division=0|1`.
- `roc_auc_score` uses average ranks instead of a quadratic positive-by-negative
  matrix, keeping memory linear for large inputs.
- Silhouette score excludes the sample itself from its own-cluster mean
  distance, matching the standard definition and scikit-learn.
- Benchmark timing no longer runs under `tracemalloc`, so memory measurement does
  not inflate fit times.
- Paired benchmark intervals use a t interval below 30 pairs and a BCa bootstrap
  above, with Nadeau–Bengio correction for resampled and k-fold protocols.
- Paired comparisons raise on non-finite metric values by default, support
  `nan_policy="omit"` with `n_dropped` reporting, and mark zero-variance
  comparisons degenerate with undefined p-values and effect sizes.

## Run the evidence

```bash
python -m pytest tests/numerical -q
python -m pytest tests/unit -q
```

Reference comparisons need the optional extra:

```bash
python -m pip install -e ".[reference]"
python -m pytest tests/numerical -q -k reference
```

Run the reproducible benchmark collection:

```bash
python benchmarks/classification/logistic_regression.py --repetitions 20
python benchmarks/regression/linear_regression.py --repetitions 20
python benchmarks/clustering/kmeans.py --repetitions 20
python benchmarks/neural_networks/mlp_training.py --repetitions 10
python benchmarks/robustness/noise_and_missing.py --repeats 10
python benchmarks/interpretability/attribution.py --epochs 80 --repeats 5
python benchmarks/optimization/optimizers.py --iterations 500
python benchmarks/statistical_validation/coverage.py --simulations 300
```

Each script writes a protocol record, `results.json` and `report.md` under
`benchmarks/results/`. See
[benchmarks/README.md](https://github.com/Scandium-Labs/Skale/blob/main/benchmarks/README.md)
for the full command lines.

## Interpretation rules

- A benchmark score is not evidence of safety, alignment, security or general
  capability.
- Numerical agreement with a reference does not imply identical convergence,
  initialization or generalization.
- Performance measurements are machine-dependent; they are not correctness
  evidence.
- Report the package version, dependency versions, dataset identity, seed, split
  strategy and repetition count with any result.
- Do not tune on the test split.
