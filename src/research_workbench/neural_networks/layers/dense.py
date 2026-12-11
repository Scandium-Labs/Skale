"""Dense (fully connected) layer.

``z = x W + b`` with ``W`` of shape ``(in_features, out_features)``.  We store the
weight in input-major order so ``x @ W`` reads exactly like the equation.
"""

from __future__ import annotations

import numpy as np

from ..initializers import get_initializer
from ..module import Module
from ..parameter import Parameter
from ..tensor import Tensor

__all__ = ["Dense"]


class Dense(Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        initializer: str = "he_normal",
        seed: int | None = None,
    ) -> None:
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be positive")
        self.training = True
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.use_bias = bool(bias)
        self.initializer = initializer
        rng = np.random.default_rng(seed)
        init = get_initializer(initializer)
        self.weight = Parameter(
            init((in_features, out_features), in_features, out_features, rng), name="weight"
        )
        self.bias: Parameter | None
        if self.use_bias:
            self.bias = Parameter(np.zeros(out_features), name="bias")
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        if x.data.shape[-1] != self.in_features:
            raise ValueError(
                f"Dense expected {self.in_features} input features, got {x.data.shape[-1]}"
            )
        output = x @ self.weight
        if self.bias is not None:
            output = output + self.bias
        return output

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (*input_shape[:-1], self.out_features)

    def get_config(self) -> dict:
        return {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "bias": self.use_bias,
            "initializer": self.initializer if isinstance(self.initializer, str) else "custom",
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"Dense({self.in_features}, {self.out_features}, bias={self.use_bias})"
