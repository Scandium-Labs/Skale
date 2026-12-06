"""Transformer building blocks: positional encoding, feed-forward and encoder."""

from __future__ import annotations

import math

import numpy as np

from ..activations import GELU, ReLU
from ..module import Module
from ..tensor import Tensor
from .attention import MultiHeadAttention
from .dense import Dense
from .dropout import Dropout
from .normalization import LayerNorm

__all__ = [
    "PositionalEncoding",
    "TransformerDecoder",
    "TransformerDecoderBlock",
    "PositionwiseFeedForward",
    "TransformerEncoderBlock",
    "TransformerEncoder",
]


class PositionalEncoding(Module):
    """Fixed sinusoidal positional encoding.

    ``PE[pos, 2i] = sin(pos / 10000^(2i/d))`` and the odd dimensions use cosine.
    The encoding is added to the input; it has no trainable parameters.
    """

    def __init__(self, max_sequence_length: int, d_model: int, base: float = 10_000.0) -> None:
        if max_sequence_length < 1 or d_model < 1:
            raise ValueError("max_sequence_length and d_model must be positive")
        if base <= 1:
            raise ValueError("base must be greater than 1")
        self.training = True
        self.max_sequence_length = int(max_sequence_length)
        self.d_model = int(d_model)
        self.base = float(base)
        positions = np.arange(self.max_sequence_length, dtype=float)[:, None]
        dimensions = np.arange(0, self.d_model, 2, dtype=float)
        div_term = np.exp(-math.log(self.base) * dimensions / self.d_model)
        encoding = np.zeros((self.max_sequence_length, self.d_model))
        encoding[:, 0::2] = np.sin(positions * div_term)
        encoding[:, 1::2] = np.cos(positions * div_term[: encoding[:, 1::2].shape[1]])
        self.encoding = encoding

    def forward(self, x: Tensor) -> Tensor:
        if x.data.ndim < 2 or x.data.shape[-1] != self.d_model:
            raise ValueError(f"expected last dimension {self.d_model}, got {x.data.shape}")
        sequence = x.data.shape[-2]
        if sequence > self.max_sequence_length:
            raise ValueError(
                f"sequence length {sequence} exceeds max_sequence_length {self.max_sequence_length}"
            )
        return x + Tensor(self.encoding[:sequence])

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    def get_config(self) -> dict:
        return {
            "max_sequence_length": self.max_sequence_length,
            "d_model": self.d_model,
            "base": self.base,
        }


class PositionwiseFeedForward(Module):
    """Two-layer feed-forward network applied independently at each position."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        activation: str = "relu",
        dropout: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if d_model < 1 or d_ff < 1:
            raise ValueError("d_model and d_ff must be positive")
        if activation not in {"relu", "gelu"}:
            raise ValueError("activation must be 'relu' or 'gelu'")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.training = True
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.activation = activation
        base = 0 if seed is None else int(seed)
        self.input = Dense(d_model, d_ff, seed=base)
        self.activation_fn = ReLU() if activation == "relu" else GELU()
        self.dropout = Dropout(dropout, seed=base + 1)
        self.output = Dense(d_ff, d_model, seed=base + 2)

    def forward(self, x: Tensor) -> Tensor:
        return self.output(self.dropout(self.activation_fn(self.input(x))))

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    def get_config(self) -> dict:
        return {
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "activation": self.activation,
            "dropout": self.dropout.p,
        }


class TransformerEncoderBlock(Module):
    """Pre-norm residual encoder block.

    ``x = x + Attention(LayerNorm(x))`` followed by
    ``x = x + FeedForward(LayerNorm(x))``.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.training = True
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ff = int(d_ff or 4 * d_model)
        base = 0 if seed is None else int(seed)
        self.norm1 = LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, num_heads, seed=base)
        self.dropout1 = Dropout(dropout, seed=base + 1)
        self.norm2 = LayerNorm(d_model)
        self.feed_forward = PositionwiseFeedForward(
            d_model, self.d_ff, dropout=dropout, seed=base + 2
        )
        self.dropout2 = Dropout(dropout, seed=base + 3)

    def forward(self, x: Tensor, mask: Tensor | np.ndarray | None = None) -> Tensor:
        attended = self.attention(self.norm1(x), mask=mask)
        x = x + self.dropout1(attended)
        fed = self.feed_forward(self.norm2(x))
        return x + self.dropout2(fed)

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    def get_config(self) -> dict:
        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "dropout": self.dropout1.p,
        }


class TransformerEncoder(Module):
    """Stack of :class:`TransformerEncoderBlock` layers."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.training = True
        self.num_layers = int(num_layers)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ff = d_ff
        self.dropout = float(dropout)
        base = 0 if seed is None else int(seed)
        self.blocks = [
            TransformerEncoderBlock(
                d_model,
                num_heads,
                d_ff=d_ff,
                dropout=dropout,
                seed=base + index * 10,
            )
            for index in range(num_layers)
        ]

    def forward(self, x: Tensor, mask: Tensor | np.ndarray | None = None) -> Tensor:
        for block in self.blocks:
            x = block(x, mask=mask)
        return x

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    def get_config(self) -> dict:
        return {
            "num_layers": self.num_layers,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "dropout": self.dropout,
        }


class TransformerDecoderBlock(Module):
    """Pre-norm decoder block with self-attention, cross-attention and FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.training = True
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ff = int(d_ff or 4 * d_model)
        base = 0 if seed is None else int(seed)
        self.norm1 = LayerNorm(d_model)
        self.self_attention = MultiHeadAttention(d_model, num_heads, seed=base)
        self.dropout1 = Dropout(dropout, seed=base + 1)
        self.norm2 = LayerNorm(d_model)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, seed=base + 2)
        self.dropout2 = Dropout(dropout, seed=base + 3)
        self.norm3 = LayerNorm(d_model)
        self.feed_forward = PositionwiseFeedForward(
            d_model, self.d_ff, dropout=dropout, seed=base + 4
        )
        self.dropout3 = Dropout(dropout, seed=base + 5)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        self_mask: Tensor | np.ndarray | None = None,
        cross_mask: Tensor | np.ndarray | None = None,
    ) -> Tensor:
        x = x + self.dropout1(self.self_attention(self.norm1(x), mask=self_mask))
        x = x + self.dropout2(self.cross_attention(self.norm2(x), mask=cross_mask, context=memory))
        x = x + self.dropout3(self.feed_forward(self.norm3(x)))
        return x

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    def get_config(self) -> dict:
        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "dropout": self.dropout1.p,
        }


class TransformerDecoder(Module):
    """Stack of decoder blocks."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.training = True
        self.num_layers = int(num_layers)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ff = d_ff
        self.dropout = float(dropout)
        base = 0 if seed is None else int(seed)
        self.blocks = [
            TransformerDecoderBlock(
                d_model, num_heads, d_ff=d_ff, dropout=dropout, seed=base + index * 10
            )
            for index in range(num_layers)
        ]

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        self_mask: Tensor | np.ndarray | None = None,
        cross_mask: Tensor | np.ndarray | None = None,
    ) -> Tensor:
        for block in self.blocks:
            x = block(x, memory, self_mask=self_mask, cross_mask=cross_mask)
        return x

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    def get_config(self) -> dict:
        return {
            "num_layers": self.num_layers,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "dropout": self.dropout,
        }
