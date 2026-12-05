"""Normalisation layers with explicit batch/feature semantics."""

from __future__ import annotations

import numpy as np

from ..module import Module
from ..parameter import Parameter
from ..tensor import Tensor

__all__ = ["BatchNorm1d", "LayerNorm"]


class BatchNorm1d(Module):
    """Batch normalisation for ``(batch, features)`` inputs.

    Training uses batch statistics and simultaneously updates running estimates
    with momentum.  Evaluation uses the running estimates, which is why
    ``model.eval()`` matters for correct inference.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
    ) -> None:
        if num_features < 1:
            raise ValueError("num_features must be positive")
        self.training = True
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.weight = Parameter(np.ones(num_features), name="gamma")
        self.bias = Parameter(np.zeros(num_features), name="beta")
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.num_batches_tracked = 0

    def forward(self, x: Tensor) -> Tensor:
        if x.data.ndim != 2 or x.data.shape[1] != self.num_features:
            raise ValueError(
                f"BatchNorm1d expected shape (batch, {self.num_features}), got {x.data.shape}"
            )
        if self.training:
            mean = x.mean(axis=0)
            centered = x - mean
            variance = (centered * centered).mean(axis=0)
            self.num_batches_tracked += 1
            self.running_mean = (
                1.0 - self.momentum
            ) * self.running_mean + self.momentum * mean.data
            self.running_var = (
                1.0 - self.momentum
            ) * self.running_var + self.momentum * variance.data
        else:
            mean = Tensor(self.running_mean)
            centered = x - mean
            variance = Tensor(self.running_var)
        normalised = centered / (variance + self.eps).sqrt()
        return normalised * self.weight + self.bias

    def get_config(self) -> dict:
        return {"num_features": self.num_features, "eps": self.eps, "momentum": self.momentum}


class LayerNorm(Module):
    """Layer normalisation over the last axis (no batch statistics)."""

    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        if normalized_shape < 1:
            raise ValueError("normalized_shape must be positive")
        self.training = True
        self.normalized_shape = int(normalized_shape)
        self.eps = float(eps)
        self.weight = Parameter(np.ones(normalized_shape), name="gamma")
        self.bias = Parameter(np.zeros(normalized_shape), name="beta")

    def forward(self, x: Tensor) -> Tensor:
        if x.data.shape[-1] != self.normalized_shape:
            raise ValueError(
                f"LayerNorm expected last dim {self.normalized_shape}, got {x.data.shape}"
            )
        mean = x.mean(axis=-1, keepdims=True)
        centered = x - mean
        variance = (centered * centered).mean(axis=-1, keepdims=True)
        return centered / (variance + self.eps).sqrt() * self.weight + self.bias

    def get_config(self) -> dict:
        return {"normalized_shape": self.normalized_shape, "eps": self.eps}
