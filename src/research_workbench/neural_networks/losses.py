"""Differentiable losses built from tensor operations.

Each loss is a :class:`~research_workbench.neural_networks.module.Module` so it
can be passed directly to the trainer.  Class methods ``from_numpy`` are provided
for metric-style use outside the graph.
"""

from __future__ import annotations

import numpy as np

from ..exceptions import ShapeError
from .activations import log_softmax
from .module import Module
from .targets import align_target
from .tensor import Tensor

__all__ = [
    "MSELoss",
    "MAELoss",
    "HuberLoss",
    "BCELoss",
    "BCEWithLogitsLoss",
    "CrossEntropyLoss",
    "HingeLoss",
    "KLDivergenceLoss",
]


class _Loss(Module):
    def __init__(self) -> None:
        self.training = True

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        raise NotImplementedError

    def get_config(self) -> dict:
        return {}

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}()"


class MSELoss(_Loss):
    """``(1/n) Σ (ŷ − y)²``."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        target = align_target(prediction, target)
        difference = prediction - target
        return (difference * difference).mean()


class MAELoss(_Loss):
    """``(1/n) Σ |ŷ − y|``; robust to outliers but non-smooth at zero."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        target = align_target(prediction, target)
        return (prediction - target).abs().mean()


class HuberLoss(_Loss):
    """Quadratic for small errors, linear for large errors."""

    def __init__(self, delta: float = 1.0) -> None:
        super().__init__()
        if delta <= 0:
            raise ValueError("delta must be positive")
        self.delta = float(delta)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        target = align_target(prediction, target)
        difference = prediction - target
        absolute = difference.abs()
        mask = Tensor((absolute.data <= self.delta).astype(float))
        quadratic = 0.5 * difference * difference
        linear = self.delta * (absolute - 0.5 * self.delta)
        return (mask * quadratic + (1.0 - mask) * linear).mean()

    def get_config(self) -> dict:
        return {"delta": self.delta}


class BCELoss(_Loss):
    """Binary cross-entropy on probabilities, with clipping for stability."""

    def __init__(self, eps: float = 1e-12) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        target = align_target(prediction, target)
        probabilities = prediction.clip(self.eps, 1.0 - self.eps)
        return -(target * probabilities.log() + (1.0 - target) * (1.0 - probabilities).log()).mean()


class BCEWithLogitsLoss(_Loss):
    """Binary cross-entropy directly from logits.

    ``max(x, 0) − x·y + log(1 + exp(−|x|))`` never exponentiates a positive
    number, so it is stable for large ``|x|``.
    """

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        target = align_target(logits, target)
        return (logits.relu() - logits * target + (1.0 + (-logits.abs()).exp()).log()).mean()


class CrossEntropyLoss(_Loss):
    """Categorical cross-entropy from unnormalised logits.

    Targets may be integer class indices (1-D) or one-hot rows (2-D).
    """

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        log_probabilities = log_softmax(logits, axis=-1)
        if target.data.ndim == 1:
            if target.data.shape[0] != logits.data.shape[0]:
                raise ShapeError(
                    f"cross-entropy received {logits.data.shape[0]} logits and "
                    f"{target.data.shape[0]} labels"
                )
            indices = target.data.astype(int)
            picked = np.take_along_axis(log_probabilities.data, indices[:, None], axis=1)[:, 0]
            loss = Tensor(picked, _children=(log_probabilities,), _op="gather")
            if loss.requires_grad:

                def _backward() -> None:
                    if loss.grad is None:
                        raise RuntimeError("backward called before gradient assignment")
                    gradient = np.zeros_like(log_probabilities.data)
                    np.put_along_axis(gradient, indices[:, None], loss.grad[:, None], axis=1)
                    log_probabilities.grad = (
                        gradient
                        if log_probabilities.grad is None
                        else log_probabilities.grad + gradient
                    )

                loss._backward = _backward
            return -loss.mean()
        target = align_target(logits, target)
        return -(target * log_probabilities).sum(axis=-1).mean()


class HingeLoss(_Loss):
    """``mean(max(0, 1 − y·ŷ))`` for labels in ``{−1, +1}``."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        target = align_target(prediction, target)
        return (1.0 - target * prediction).relu().mean()


class KLDivergenceLoss(_Loss):
    """``Σ p log(p / q)`` with ``p`` the (constant) target distribution."""

    def __init__(self, eps: float = 1e-12) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        target = align_target(prediction, target)
        probabilities = prediction.clip(self.eps, 1.0)
        safe_target = target.clip(self.eps, 1.0)
        return (target * (safe_target.log() - probabilities.log())).sum(axis=-1).mean()
