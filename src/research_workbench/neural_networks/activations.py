"""Activation functions and their module wrappers.

All functions operate on :class:`~research_workbench.neural_networks.tensor.Tensor`
objects so that gradients are recorded automatically.
"""

from __future__ import annotations

import math

from .module import Module
from .tensor import Tensor

__all__ = [
    "relu",
    "leaky_relu",
    "sigmoid",
    "tanh",
    "elu",
    "gelu",
    "softmax",
    "log_softmax",
    "ReLU",
    "LeakyReLU",
    "Sigmoid",
    "Tanh",
    "ELU",
    "GELU",
    "Softmax",
]


def relu(x: Tensor) -> Tensor:
    """``max(0, x)``.  Gradient is zero for negative inputs (dead-unit risk)."""

    return x.relu()


def leaky_relu(x: Tensor, alpha: float = 0.01) -> Tensor:
    """``x if x > 0 else αx``; keeps a non-zero gradient for negative inputs."""

    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    return x.relu() - alpha * (-x).relu()


def sigmoid(x: Tensor) -> Tensor:
    return x.sigmoid()


def tanh(x: Tensor) -> Tensor:
    return x.tanh()


def elu(x: Tensor, alpha: float = 1.0) -> Tensor:
    """``x if x > 0 else α(e^x − 1)``."""

    positive = x.relu()
    negative = alpha * ((x * (x.data <= 0)).exp() - 1.0)
    mask = Tensor((x.data > 0).astype(float))
    return positive + (1.0 - mask) * negative


def gelu(x: Tensor) -> Tensor:
    """Gaussian Error Linear Unit (tanh approximation)."""

    coefficient = math.sqrt(2.0 / math.pi)
    inner = coefficient * (x + 0.044715 * (x**3))
    return 0.5 * x * (1.0 + inner.tanh())


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Numerically stable softmax (shift by the row maximum)."""

    shifted = x - x.max(axis=axis, keepdims=True)
    exponentials = shifted.exp()
    return exponentials / exponentials.sum(axis=axis, keepdims=True)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    """``log softmax(x) = x − max − log Σ exp(x − max)``."""

    shifted = x - x.max(axis=axis, keepdims=True)
    return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()


class _ActivationModule(Module):
    def __init__(self) -> None:
        self.training = True

    def get_config(self) -> dict:
        return {}

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}()"


class ReLU(_ActivationModule):
    def forward(self, x: Tensor) -> Tensor:
        return relu(x)


class LeakyReLU(_ActivationModule):
    def __init__(self, alpha: float = 0.01) -> None:
        super().__init__()
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.alpha = float(alpha)

    def forward(self, x: Tensor) -> Tensor:
        return leaky_relu(x, self.alpha)

    def get_config(self) -> dict:
        return {"alpha": self.alpha}


class Sigmoid(_ActivationModule):
    def forward(self, x: Tensor) -> Tensor:
        return sigmoid(x)


class Tanh(_ActivationModule):
    def forward(self, x: Tensor) -> Tensor:
        return tanh(x)


class ELU(_ActivationModule):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = float(alpha)

    def forward(self, x: Tensor) -> Tensor:
        return elu(x, self.alpha)

    def get_config(self) -> dict:
        return {"alpha": self.alpha}


class GELU(_ActivationModule):
    def forward(self, x: Tensor) -> Tensor:
        return gelu(x)


class Softmax(_ActivationModule):
    def forward(self, x: Tensor) -> Tensor:
        return softmax(x)
