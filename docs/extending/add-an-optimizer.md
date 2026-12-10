# Add an optimiser

Optimisers operate on `Parameter` objects from the autograd engine. Subclass
`Optimizer` and implement `step`. `zero_grad`, `set_learning_rate` and parameter
storage are inherited.

## Contract

| Member | Requirement |
| --- | --- |
| `step()` | Update `parameter.data` using `parameter.grad` |
| `zero_grad()` | Inherited; clears gradients |
| `reset_state()` | Clear accumulated moments/step counters |
| `state_dict()` | Return arrays, lists of arrays and JSON-safe scalars |
| `name` | Short identifier used in logs and reports |

Checkpoint encoding supports NumPy arrays, lists of arrays and
`int`/`float`/`bool`/`str`/`None`. Any other object is rejected, so do not store
callables or custom classes in optimiser state.

## Example: sign gradient descent

```python
import numpy as np

from research_workbench.neural_networks import Optimizer


class SignSGD(Optimizer):
    name = "sign_sgd"

    def __init__(self, parameters, learning_rate: float = 0.01) -> None:
        super().__init__(parameters, learning_rate)
        self.steps = 0

    def step(self) -> None:
        for parameter in self.parameters:
            if parameter.grad is None:
                continue
            parameter.data -= self.learning_rate * np.sign(parameter.grad)
        self.steps += 1

    def reset_state(self) -> None:
        self.steps = 0

    def state_dict(self) -> dict:
        return {"steps": self.steps}
```

## Use it

```python
from research_workbench.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
from research_workbench.training import Trainer

model = Sequential([Dense(2, 8, seed=0), ReLU(), Dense(8, 1, seed=1)])
trainer = Trainer(model, SignSGD(model.parameters(), 0.01), BCEWithLogitsLoss(), seed=0)
```

## Rules

- Never update a parameter whose gradient is `None`.
- Keep updates deterministic given the same inputs and state.
- Do not silently change the meaning of `learning_rate`.
- Add a test that one step matches the update equation exactly.
- Add a checkpoint round-trip test if you add persistent state.
