"""Scaled dot-product attention and multi-head attention.

Shapes follow ``(batch, sequence, features)``.  Masks are additive (0 / -inf) or
boolean (True means allowed).
"""

from __future__ import annotations

import math

import numpy as np

from ..activations import softmax
from ..module import Module
from ..tensor import Tensor
from .dense import Dense

__all__ = ["scaled_dot_product_attention", "MultiHeadAttention"]


def _swap_last_two(tensor: Tensor) -> Tensor:
    axes = list(range(tensor.data.ndim))
    axes[-1], axes[-2] = axes[-2], axes[-1]
    return tensor.transpose(*axes)


def _mask_tensor(mask, scores: Tensor) -> Tensor:
    values = mask.data if isinstance(mask, Tensor) else np.asarray(mask)
    if values.dtype == bool:
        values = np.where(values, 0.0, -np.inf)
    return Tensor(values.astype(float))


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | np.ndarray | None = None,
) -> Tensor:
    """``softmax(QKᵀ/√d + mask) V`` with batched leading dimensions."""

    if query.data.ndim < 2 or key.data.ndim < 2 or value.data.ndim < 2:
        raise ValueError("query, key and value must have at least 2 dimensions")
    if query.data.shape[-1] != key.data.shape[-1]:
        raise ValueError("query and key feature dimensions must match")
    if key.data.shape[-2] != value.data.shape[-2]:
        raise ValueError("key and value sequence lengths must match")
    scale = 1.0 / math.sqrt(query.data.shape[-1])
    scores = (query @ _swap_last_two(key)) * scale
    if mask is not None:
        scores = scores + _mask_tensor(mask, scores)
    if np.any(np.all(np.isneginf(scores.data), axis=-1)):
        raise ValueError("attention mask masks every key for at least one query")
    weights = softmax(scores, axis=-1)
    return weights @ value


class MultiHeadAttention(Module):
    """Multi-head self-attention with learned projections."""

    def __init__(self, d_model: int, num_heads: int, seed: int | None = None) -> None:
        if d_model < 1 or num_heads < 1:
            raise ValueError("d_model and num_heads must be positive")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.training = True
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        base = 0 if seed is None else int(seed)
        self.query = Dense(d_model, d_model, seed=base)
        self.key = Dense(d_model, d_model, seed=base + 1)
        self.value = Dense(d_model, d_model, seed=base + 2)
        self.output = Dense(d_model, d_model, seed=base + 3)

    def _split_heads(self, tensor: Tensor) -> Tensor:
        batch, sequence, features = tensor.data.shape
        return tensor.reshape(batch, sequence, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def _merge_heads(self, tensor: Tensor) -> Tensor:
        batch, heads, sequence, head_dim = tensor.data.shape
        return tensor.transpose(0, 2, 1, 3).reshape(batch, sequence, heads * head_dim)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | np.ndarray | None = None,
        context: Tensor | None = None,
    ) -> Tensor:
        if x.data.ndim != 3 or x.data.shape[-1] != self.d_model:
            raise ValueError(f"expected (batch, sequence, {self.d_model}), got {x.data.shape}")
        context_tensor = x if context is None else context
        if context_tensor.data.ndim != 3 or context_tensor.data.shape[-1] != self.d_model:
            raise ValueError(
                f"expected context (batch, sequence, {self.d_model}), "
                f"got {context_tensor.data.shape}"
            )
        query = self._split_heads(self.query(x))
        key = self._split_heads(self.key(context_tensor))
        value = self._split_heads(self.value(context_tensor))
        attended = scaled_dot_product_attention(query, key, value, mask=mask)
        return self.output(self._merge_heads(attended))

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    def get_config(self) -> dict:
        return {"d_model": self.d_model, "num_heads": self.num_heads}
