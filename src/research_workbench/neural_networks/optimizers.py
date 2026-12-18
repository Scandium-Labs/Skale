"""Optimisers for tensor parameters.

The update equations are shared in spirit with
``research_workbench.math_engine.optimisation``; here they operate on
:class:`~research_workbench.neural_networks.tensor.Parameter` objects and are
applied by the trainer.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from .tensor import Parameter

__all__ = [
    "Optimizer",
    "SGD",
    "Momentum",
    "AdaGrad",
    "RMSProp",
    "Adam",
    "AdamW",
    "clip_grad_norm",
    "get_optimizer",
]


class Optimizer:
    name = "optimizer"
    STATE_KEYS: frozenset[str] = frozenset()

    def __init__(self, parameters: Iterable[Parameter], learning_rate: float = 0.01) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        self.parameters = list(parameters)
        self.learning_rate = float(learning_rate)

    def step(self) -> None:
        raise NotImplementedError

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.grad = None

    def set_learning_rate(self, learning_rate: float) -> None:
        self.learning_rate = float(learning_rate)

    def reset_state(self) -> None:
        """Forget accumulated optimiser state (moments, accumulators, step count)."""

    def state_dict(self) -> dict:
        return {}

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}(learning_rate={self.learning_rate})"


class SGD(Optimizer):
    """``θ ← θ − η g`` with optional momentum and weight decay."""

    name = "sgd"

    def __init__(
        self,
        parameters: Iterable[Parameter],
        learning_rate: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters, learning_rate)
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        if weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.velocity = [np.zeros_like(parameter.data) for parameter in self.parameters]

    def step(self) -> None:
        for index, parameter in enumerate(self.parameters):
            if parameter.grad is None:
                continue
            gradient = parameter.grad + self.weight_decay * parameter.data
            if self.momentum:
                self.velocity[index] = self.momentum * self.velocity[index] + gradient
                gradient = self.velocity[index]
            parameter.data -= self.learning_rate * gradient

    def reset_state(self) -> None:
        self.velocity = [np.zeros_like(parameter.data) for parameter in self.parameters]


class Momentum(SGD):
    """SGD with a non-zero default momentum."""

    name = "momentum"

    def __init__(
        self,
        parameters,
        learning_rate: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters, learning_rate, momentum, weight_decay)


class AdaGrad(Optimizer):
    """Per-parameter step sizes that shrink with accumulated squared gradients."""

    name = "adagrad"

    def __init__(self, parameters, learning_rate: float = 0.01, eps: float = 1e-8) -> None:
        super().__init__(parameters, learning_rate)
        self.eps = float(eps)
        self.accumulator = [np.zeros_like(parameter.data) for parameter in self.parameters]

    def step(self) -> None:
        for index, parameter in enumerate(self.parameters):
            if parameter.grad is None:
                continue
            self.accumulator[index] += parameter.grad * parameter.grad
            parameter.data -= (
                self.learning_rate * parameter.grad / (np.sqrt(self.accumulator[index]) + self.eps)
            )

    def reset_state(self) -> None:
        self.accumulator = [np.zeros_like(parameter.data) for parameter in self.parameters]


class RMSProp(Optimizer):
    """Exponentially decayed squared-gradient accumulator."""

    name = "rmsprop"

    def __init__(
        self,
        parameters,
        learning_rate: float = 0.001,
        beta: float = 0.9,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(parameters, learning_rate)
        self.beta = float(beta)
        self.eps = float(eps)
        self.accumulator = [np.zeros_like(parameter.data) for parameter in self.parameters]

    def step(self) -> None:
        for index, parameter in enumerate(self.parameters):
            if parameter.grad is None:
                continue
            self.accumulator[index] = (
                self.beta * self.accumulator[index] + (1.0 - self.beta) * parameter.grad**2
            )
            parameter.data -= (
                self.learning_rate * parameter.grad / (np.sqrt(self.accumulator[index]) + self.eps)
            )

    def reset_state(self) -> None:
        self.accumulator = [np.zeros_like(parameter.data) for parameter in self.parameters]


class Adam(Optimizer):
    """Adam with bias correction (Kingma & Ba, 2014)."""

    name = "adam"
    STATE_KEYS = frozenset({"t", "first", "second"})

    def __init__(
        self,
        parameters,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters, learning_rate)
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("betas must be in [0, 1)")
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.first = [np.zeros_like(parameter.data) for parameter in self.parameters]
        self.second = [np.zeros_like(parameter.data) for parameter in self.parameters]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        correction1 = 1.0 - self.beta1**self.t
        correction2 = 1.0 - self.beta2**self.t
        for index, parameter in enumerate(self.parameters):
            if parameter.grad is None:
                continue
            gradient = parameter.grad
            if self.weight_decay:
                gradient = gradient + self.weight_decay * parameter.data
            self.first[index] = self.beta1 * self.first[index] + (1.0 - self.beta1) * gradient
            self.second[index] = (
                self.beta2 * self.second[index] + (1.0 - self.beta2) * gradient * gradient
            )
            m_hat = self.first[index] / correction1
            v_hat = self.second[index] / correction2
            parameter.data -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)

    def state_dict(self) -> dict:
        return {
            "t": self.t,
            "first": [array.copy() for array in self.first],
            "second": [array.copy() for array in self.second],
        }

    def reset_state(self) -> None:
        self.first = [np.zeros_like(parameter.data) for parameter in self.parameters]
        self.second = [np.zeros_like(parameter.data) for parameter in self.parameters]
        self.t = 0


class AdamW(Adam):
    """Adam with decoupled weight decay (Loshchilov & Hutter, 2019).

    Weight decay multiplies the weights directly instead of entering the
    adaptive denominator, which changes the effective regularisation.
    """

    name = "adamw"

    def __init__(
        self, parameters, learning_rate: float = 0.001, weight_decay: float = 0.01, **kwargs
    ) -> None:
        super().__init__(parameters, learning_rate, weight_decay=0.0, **kwargs)
        self.decoupled_weight_decay = float(weight_decay)

    def step(self) -> None:
        if self.decoupled_weight_decay:
            for parameter in self.parameters:
                parameter.data -= self.learning_rate * self.decoupled_weight_decay * parameter.data
        super().step()


def clip_grad_norm(parameters: Sequence[Parameter], max_norm: float) -> float:
    """Rescale gradients in place when their global L2 norm exceeds ``max_norm``."""

    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(np.sum(parameter.grad * parameter.grad))
    total_norm = float(np.sqrt(total))
    if total_norm > max_norm and total_norm > 0:
        scale = max_norm / (total_norm + 1e-12)
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad *= scale
    return total_norm


def get_optimizer(name: str, parameters, **kwargs) -> Optimizer:
    registry = {
        "sgd": SGD,
        "momentum": Momentum,
        "adagrad": AdaGrad,
        "rmsprop": RMSProp,
        "adam": Adam,
        "adamw": AdamW,
    }
    try:
        return registry[name.lower()](parameters, **kwargs)
    except KeyError as exc:
        raise ValueError(f"unknown optimizer {name!r}; choose from {sorted(registry)}") from exc
