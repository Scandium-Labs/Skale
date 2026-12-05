"""Shape manipulation layers."""

from __future__ import annotations

from ..module import Module
from ..tensor import Tensor

__all__ = ["Flatten"]


class Flatten(Module):
    """Collapse every dimension except the batch dimension."""

    def __init__(self) -> None:
        self.training = True

    def forward(self, x: Tensor) -> Tensor:
        if x.data.ndim < 2:
            return x.reshape(1, -1)
        return x.reshape(x.data.shape[0], -1)

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        product = 1
        for size in input_shape[1:]:
            product *= size
        return (input_shape[0], product)
