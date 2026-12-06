# Release evidence — 0.7.0

Date: 2026-12-06  
Branch: `feat/research-lab-dashboard`  
Baseline: `76b0cf0` (0.5.0, 270 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **287 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile | clean |
| Secret scan | clean |
| `examples/model_breadth.py` | executes |
| Wheel + sdist | built |

## Classical models

| Model | Evidence |
| --- | --- |
| `KNeighborsClassifier` | blobs > 0.95, probabilities sum to 1, `.score()` works |
| `KNeighborsRegressor` | regression R² > 0.5, `.score()` works |
| `GaussianNB` | blobs > 0.9, probabilities sum to 1 |
| `DecisionTreeClassifier` | XOR > 0.9, depth limit changes fit, importances sum to 1 |
| `RandomForestClassifier` | moons > 0.9, deterministic under seed, 25 estimators |

## Neural layers

- Embedding: lookup shape, index validation, scatter-add gradient counts.
- Conv2D: output shape, finite-difference gradient for weights and bias.
- MaxPool2D: forward maxima and gradient routing.
- Scaled attention: finite-difference gradients for Q, K and V.
- MultiHeadAttention: shape and causal-mask invariance for earlier tokens.

## Correctness fix

All classical estimators inherited `BaseModel` before `ClassifierMixin`,
`RegressorMixin` or `ClusterMixin`, which shadowed `.score()`. Inheritance order is
corrected and regression tests now assert `.score()` on KNN, NB, trees, linear,
logistic and k-means.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/unit/test_classical_breadth.py` | 9 |
| `tests/numerical/test_neural_breadth_gradients.py` | 8 |
| **Total suite** | **287** |

## Known limitations

- Conv2D/MaxPool2D use Python loops; large images are slow.
- No dilation, grouped or transposed convolution.
- No positional encoding or full transformer block.
- Attention memory grows with sequence².
- Gaussian NB assumes conditional independence; KNN requires scaled features.

## Build and clean-install evidence

```text
dist/ai_research_workbench-0.7.0-py3-none-any.whl   177 KB
dist/ai_research_workbench-0.7.0.tar.gz             131 KB

version: 0.7.0
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
random forest accuracy: 0.983
convolution: (1, 2, 4, 4)
attention: (2, 3, 4)
```
