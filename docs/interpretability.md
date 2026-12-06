# Interpretability

Two levels are deliberately distinguished:

- **Global importance:** permutation importance measures metric degradation when
  a feature is shuffled across a dataset.
- **Local attribution:** Integrated Gradients attributes one prediction to input
  features relative to a chosen baseline.

Neither is a causal claim.

## Permutation importance

```python
from research_workbench.interpretability import permutation_importance
importance = permutation_importance(model, X, y, accuracy_score, n_repeats=5)
```

Correlated features share importance; shuffling one can understate another.

## Partial dependence

```python
from research_workbench.interpretability import partial_dependence
pd = partial_dependence(model, X, feature=0, response="predict_proba")
```

This is the average model response while sweeping a feature, not a causal effect.

## Integrated Gradients

For input `x`, baseline `x'` and scalar output `F`:

$$
IG_i(x)=(x_i-x'_i)\int_0^1
\frac{\partial F(x'+\alpha(x-x'))}{\partial x_i}\,d\alpha
$$

```python
from research_workbench.interpretability import integrated_gradients

result = integrated_gradients(
    model, X_sample,
    baseline=0.0,
    target=0,
    steps=64,
)
print(result.completeness_summary())
print(result.summary())
```

Requirements:

- the model is a workbench `Tensor` model and the selected output is
  differentiable with respect to the input;
- the baseline is explicit and broadcastable to the input shape;
- `steps` controls the midpoint Riemann approximation;
- model parameters/training mode are restored after attribution.

Completeness error is `sum(attributions) − (F(x) − F(baseline))`. For linear
models with a zero baseline it is essentially zero. For nonlinear models, use
more steps and report the error.

## Limitations

- Attribution relative to a baseline is not a unique or causal explanation.
- A different baseline can change attributions.
- Integrated Gradients requires differentiable workbench models; classical
  estimators and arbitrary Python callables are unsupported.
- SHAP is not included; a future adapter must remain optional and preserve
  provenance.
- Permutation importance and partial dependence can mislead with correlated
  features.
