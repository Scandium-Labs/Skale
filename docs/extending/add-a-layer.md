# Add a layer

A layer is a `Module` that maps a `Tensor` to a `Tensor` and registers any
learnable arrays as `Parameter` attributes. Parameter discovery is automatic:
plain `Parameter` attributes and lists of them are found by `named_parameters`.

## Contract

| Member | Requirement |
| --- | --- |
| `forward(x)` | Accept and return a `Tensor`; validate the last dimension |
| `get_config()` | Return constructor arguments as JSON-safe values |
| `output_shape(shape)` | Return the output shape without running data |
| Parameter attributes | `Parameter` objects; initialise with an explicit seed |
| `training` | Inherited; branch on it only for stochastic/training-only behaviour |

## Example: diagonal scaling layer

```python
import numpy as np

from research_workbench.neural_networks import Module, Parameter, Tensor


class DiagonalScale(Module):
    """Element-wise learnable scale for the last axis."""

    def __init__(self, features: int, seed: int | None = None) -> None:
        if features < 1:
            raise ValueError("features must be positive")
        self.training = True
        self.features = int(features)
        rng = np.random.default_rng(seed)
        self.scale = Parameter(rng.normal(1.0, 0.01, size=features), name="scale")

    def forward(self, x: Tensor) -> Tensor:
        if x.data.shape[-1] != self.features:
            raise ValueError(f"expected last dim {self.features}, got {x.data.shape}")
        return x * self.scale

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    def get_config(self) -> dict:
        return {"features": self.features}
```

## Use it

```python
from research_workbench.neural_networks import Dense, ReLU, Sequential

model = Sequential([Dense(4, 8, seed=0), ReLU(), DiagonalScale(8, seed=1), Dense(8, 3, seed=2)])
```

## Gradient checks

Add a finite-difference check for at least one input:

```python
import numpy as np

from research_workbench.math_engine import numerical_gradient_check, central_difference

report = numerical_gradient_check(
    analytic=lambda point: 2.0 * point,
    numeric=lambda point: np.array(
        [central_difference(lambda value: float(value**2), float(component)) for component in point]
    ),
    point=np.array([3.0]),
)
assert report["passed"]
```

For layers with new backward logic, verify both the input gradient and the
parameter gradient.

## Rules

- Do not mutate input tensors in place unless the operation explicitly documents it.
- Keep `get_config` values JSON-safe so layers can be described and archived.
- Do not add a dependency; use NumPy.
- Add tests for shape errors, forward values, backward gradients and `eval()` mode.
