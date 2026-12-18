"""Embedding lookup layer with scatter-add gradients."""

from __future__ import annotations

import numpy as np

from ..module import Module
from ..parameter import Parameter
from ..tensor import Tensor

__all__ = ["Embedding"]


class Embedding(Module):
    """Map integer indices to dense vectors.

    Input values are cast to integers; the layer has no gradient with respect to
    the indices.  Gradients are scattered back into the embedding table.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, seed: int | None = None) -> None:
        if num_embeddings < 1 or embedding_dim < 1:
            raise ValueError("num_embeddings and embedding_dim must be positive")
        self.training = True
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        rng = np.random.default_rng(seed)
        self.weight = Parameter(
            rng.normal(0.0, 1.0 / np.sqrt(embedding_dim), size=(num_embeddings, embedding_dim)),
            name="weight",
        )

    def forward(self, x: Tensor) -> Tensor:
        indices = np.asarray(x.data, dtype=float)
        if not np.all(np.equal(np.mod(indices, 1), 0)):
            raise ValueError("Embedding input must contain integer-valued indices")
        indices = indices.astype(int)
        if indices.size and (indices.min() < 0 or indices.max() >= self.num_embeddings):
            raise ValueError(
                f"Embedding indices must be in [0, {self.num_embeddings - 1}], "
                f"got [{indices.min()}, {indices.max()}]"
            )
        values = self.weight.data[indices]
        out = Tensor._wrap(values, (self.weight,), "embedding")
        if out.requires_grad:
            flat_indices = indices.reshape(-1)

            def _backward() -> None:
                if out.grad is None:
                    raise RuntimeError("backward called before gradient assignment")
                gradient = out.grad.reshape(-1, self.embedding_dim)
                if self.weight.grad is None:
                    self.weight.grad = np.zeros_like(self.weight.data)
                np.add.at(self.weight.grad, flat_indices, gradient)

            out._backward = _backward
        return out

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (*input_shape, self.embedding_dim)

    def get_config(self) -> dict:
        return {"num_embeddings": self.num_embeddings, "embedding_dim": self.embedding_dim}
