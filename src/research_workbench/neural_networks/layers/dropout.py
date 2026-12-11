"""Dropout: inverted dropout during training, identity at inference."""

from __future__ import annotations

import numpy as np

from ..module import Module
from ..tensor import Tensor

__all__ = ["Dropout"]


class Dropout(Module):
    """Zero each activation with probability ``p`` and rescale survivors by
    ``1/(1−p)`` so the expected value is unchanged.

    The mask is regenerated every forward pass, which is what makes dropout a
    stochastic regulariser.  At evaluation time the layer is the identity.
    """

    def __init__(self, p: float = 0.5, seed: int | None = None) -> None:
        if not 0.0 <= p < 1.0:
            raise ValueError("p must be in [0, 1)")
        self.training = True
        self.p = float(p)
        self.rng = np.random.default_rng(seed)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = np.asarray(self.rng.random(x.data.shape) >= self.p, dtype=float) / (1.0 - self.p)
        return x * Tensor(keep)

    def get_config(self) -> dict:
        return {"p": self.p}
