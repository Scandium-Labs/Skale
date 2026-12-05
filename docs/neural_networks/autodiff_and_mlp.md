# Automatic differentiation and MLPs

## The graph

Every `Tensor` stores:

- `data` — a NumPy array;
- `requires_grad` — whether it participates in the graph;
- `grad` — accumulated gradient (or `None`);
- `_prev` — parent tensors;
- `_backward` — a closure that propagates the incoming gradient to parents.

`backward()` builds a topological order (parents before children), seeds the output gradient with ones, then calls each `_backward` in reverse order.

```python
from research_workbench.neural_networks import Tensor

x = Tensor(2.0, requires_grad=True)
y = (x * 3.0 + 1.0) ** 2
y.backward()
print(x.grad)     # 2 * (3x + 1) * 3 = 42
```

Inspect the graph:

```python
from research_workbench.neural_networks.graph import graph_description

for node in graph_description(y):
    print(node["operation"], node["shape"], node["parents"])
```

## Broadcasting

NumPy silently expands shapes. The backward pass must undo that expansion:

```python
def unbroadcast(gradient, shape):
    while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = gradient.sum(axis=axis, keepdims=True)
    return gradient.reshape(shape)
```

Without this, a bias of shape `(out,)` added to a batch `(n, out)` would receive a gradient of shape `(n, out)` instead of `(out,)`.

## A dense layer

Forward:

$$
Z = XW + b
$$

Backward:

$$
\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Z}W^\top, \qquad
\frac{\partial L}{\partial W} = X^\top\frac{\partial L}{\partial Z}, \qquad
\frac{\partial L}{\partial b} = \sum_i \frac{\partial L}{\partial Z_i}
$$

The implementation performs these as tensor operations, so the same machinery handles any batch size.

## Gradient checking

For every parameter $\theta$:

$$
\frac{\partial L}{\partial \theta} \approx \frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon}
$$

The test suite runs this comparison for every elementwise operation, matmul, layer, and loss. Typical tolerance is `1e-5` with `epsilon = 1e-6`.

## Stable losses

- Sigmoid: branch on the sign of the input.
- Softmax: subtract the maximum before exponentiating.
- BCE-with-logits: `max(z,0) − zy + log(1 + exp(−|z|))`.
- Cross-entropy: log-softmax plus gather for integer labels.

The cross-entropy gather path is a common source of sign errors; it is tested against finite differences for both integer and one-hot targets.

## Training loop

```python
for batch in batches:
    optimizer.zero_grad()
    predictions = model(X_batch)
    loss = criterion(predictions, y_batch)
    loss.backward()
    clip_grad_norm(model.parameters(), max_norm)
    optimizer.step()
```

`Trainer` implements exactly this, with history recording, validation, callbacks and early stopping.

## Architecture summary

```python
model = Sequential([Dense(2, 16), ReLU(), Dense(16, 1)])
print(model.summary(input_shape=(None, 2)))
```

```
Model: Sequential

Layer                   Output Shape              Parameters
------------------------------------------------------------
Input                   (None, 2)                          0
Dense(in_features=2, out_features=16, ...)  (None, 16)       48
ReLU                    (None, 16)                         0
Dense(in_features=16, out_features=1, ...)  (None, 1)       17
------------------------------------------------------------
Total parameters: 65
```

Parameter counts are computed from the actual tensors, not from a hard-coded string.
