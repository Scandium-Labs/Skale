# Numerical correctness matrix — 1.7.0

Coverage is not correctness. This matrix maps public numerical components to the
tests that establish their behaviour.

| Component | Forward | Gradients | Edge cases | Reference |
| --- | --- | --- | --- | --- |
| Tensor arithmetic/broadcast | property tests + unit | finite differences | broadcasting, scalars | independent finite differences |
| Tensor reductions (`sum`/`mean`) | property tests | property/unit | axis, keepdims | manual values |
| Matmul / batched matmul | unit/property | finite differences | batch dimensions | manual/numeric |
| Reshape/transpose/stack/getitem | unit/property | property | slices, stacking | manual values |
| Activations | unit | finite differences | large magnitudes | known formulas |
| Losses (MSE/MAE/Huber/BCE/CE) | unit/reference | finite differences | extreme logits, zero denominators | scikit-learn log loss/BCE |
| Dense/Dropout/Normalisation | unit | MLP gradient check | train/eval, running stats | manual shapes |
| Embedding | unit | scatter-add counts | invalid indices | manual counts |
| Conv2D/MaxPool2D | unit | finite differences/routing | padding, stride, ties | manual geometry |
| Attention/MHA/transformer blocks | unit | finite differences + finite grads | causal/full masks, memory | shape/causal invariants |
| RNN/GRU/LSTM | unit | finite grads + cell finite difference | final-only/initial state | manual shapes |
| Optimisers | hand-derived first step | N/A | zero grads, reset, invalid rates | hand equations |
| Classical estimators | unit | N/A | depth/leaf/C/seed | optional sklearn amplitude/accuracy |
| Metrics/evaluators | known-answer unit | N/A | single class, constant targets, empty | scikit-learn/SciPy |
| Splitters/scalers/pipeline | unit | N/A | zero variance, stratified, leakage | invariants |
| Search/cross-validation | unit | N/A | invalid grids, fold reproducibility | invariant checks |
| Benchmark statistics | unit | N/A | constant differences, Holm | hand values |
| RL tabular | unit | N/A | walls/obstacles, terminal states | Bellman hand checks |

## Numerical stability suite

`tests/numerical/test_stability_suite.py` covers:

- large positive/negative softmax and log-sum-exp offsets;
- sigmoid extremes;
- singular and ill-conditioned matrices;
- zero-variance scaler columns;
- constant targets and single-class evaluation;
- non-finite/empty dataset and evaluator inputs;
- fully masked attention queries (explicit error);
- partial attention masks;
- long recurrent sequences.

## Autograd properties

`tests/numerical/test_autograd_properties.py` and the existing gradient tests
cover:

- broadcast binary gradients;
- batched matmul gradients;
- axis reductions;
- `stack` and `getitem`;
- `no_grad`;
- repeated graph use and documented accumulation semantics.

## Reproducibility and leakage

`tests/unit/test_reproducibility_contracts.py` covers seed repeatability,
independent generators, model initialisation, split determinism, split manifests,
train-only scaler statistics, benchmark seed repeatability and k-means label
reproducibility.

`tests/unit/test_pipeline.py` verifies feature-pipeline fit/transform separation:
transforming test data never refits training statistics.

## Public contracts

`tests/public_api/` covers imports, optional-dependency isolation, compatibility,
stable signatures, schemas and the stable inventory.

## Known gaps

- No bitwise cross-hardware guarantee.
- Non-smooth operations test documented tie/subgradient conventions, not a unique
  derivative.
- Loop-based convolution and recurrent layers are correctness references, not
  performance kernels.
