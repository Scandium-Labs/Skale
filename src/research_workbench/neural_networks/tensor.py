"""A small, inspectable reverse-mode automatic differentiation tensor.

Design goals
------------
1. **Explicit graph.**  Every operation records its parents and a local backward
   function.  ``backward()`` traverses the graph in reverse topological order.
2. **Broadcasting-aware gradients.**  NumPy broadcasts silently; the backward
   pass must sum gradients back to each operand's original shape.
3. **No hidden numerical tricks.**  Unstable functions such as sigmoid and
   cross-entropy have dedicated stable forms.

The engine is intentionally compact.  It supports the subset of operations needed
by the workbench's layers, losses and optimisers, and it is validated against
finite differences in ``tests/numerical``.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager

import numpy as np

__all__ = ["Tensor", "Parameter", "no_grad", "grad_enabled"]

_GRAD_ENABLED = True


@contextmanager
def no_grad():
    """Disable graph construction inside the context (evaluation, sampling)."""

    global _GRAD_ENABLED
    previous = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = previous


def grad_enabled() -> bool:
    return _GRAD_ENABLED


def _unbroadcast(gradient: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum ``gradient`` down to ``shape`` after NumPy broadcasting."""

    while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = gradient.sum(axis=axis, keepdims=True)
    return gradient.reshape(shape)


def _accumulate(tensor: Tensor, gradient: np.ndarray) -> None:
    if not tensor.requires_grad:
        return
    if tensor.grad is None:
        tensor.grad = np.zeros_like(tensor.data)
    tensor.grad += gradient


def _checked_grad(tensor: Tensor) -> np.ndarray:
    if tensor.grad is None:
        raise RuntimeError("backward() called before a gradient was assigned")
    return tensor.grad


class Tensor:
    """An N-dimensional array that remembers how it was produced."""

    __slots__ = ("data", "requires_grad", "grad", "_backward", "_prev", "_op")
    data: np.ndarray
    requires_grad: bool
    grad: np.ndarray | None
    _backward: Callable[[], None]
    _prev: tuple[Tensor, ...]
    _op: str

    def __init__(
        self,
        data,
        requires_grad: bool | None = None,
        _children: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        if requires_grad is None:
            requires_grad = any(child.requires_grad for child in _children)
        self.requires_grad = bool(requires_grad) and _GRAD_ENABLED
        self.grad: np.ndarray | None = None
        self._backward = lambda: None
        self._prev = tuple(child for child in _children if child.requires_grad)
        self._op = _op

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _wrap(data: np.ndarray, children: tuple[Tensor, ...], op: str) -> Tensor:
        return Tensor(data, _children=children, _op=op)

    def _binary(self, other, op: str, forward, backward_self, backward_other) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor._wrap(forward(self.data, other.data), (self, other), op)
        if out.requires_grad:

            def _backward() -> None:
                grad = _checked_grad(out)
                _accumulate(
                    self, _unbroadcast(backward_self(grad, self.data, other.data), self.data.shape)
                )
                _accumulate(
                    other,
                    _unbroadcast(backward_other(grad, self.data, other.data), other.data.shape),
                )

            out._backward = _backward
        return out

    # -------------------------------------------------------------- shape
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def __len__(self) -> int:
        return self.data.shape[0]

    def item(self) -> float:
        return float(self.data.item())

    def numpy(self) -> np.ndarray:
        return self.data

    def detach(self) -> Tensor:
        return Tensor(self.data.copy())

    def zero_grad(self) -> None:
        self.grad = None

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad}, data={self.data!r})"

    # --------------------------------------------------------- arithmetic
    def __add__(self, other) -> Tensor:
        return self._binary(other, "add", np.add, lambda g, a, b: g, lambda g, a, b: g)

    def __radd__(self, other) -> Tensor:
        return self.__add__(other)

    def __sub__(self, other) -> Tensor:
        return self._binary(other, "sub", np.subtract, lambda g, a, b: g, lambda g, a, b: -g)

    def __rsub__(self, other) -> Tensor:
        return Tensor(other).__sub__(self)

    def __mul__(self, other) -> Tensor:
        return self._binary(other, "mul", np.multiply, lambda g, a, b: g * b, lambda g, a, b: g * a)

    def __rmul__(self, other) -> Tensor:
        return self.__mul__(other)

    def __truediv__(self, other) -> Tensor:
        return self._binary(
            other,
            "div",
            np.divide,
            lambda g, a, b: g / b,
            lambda g, a, b: -g * a / (b * b),
        )

    def __rtruediv__(self, other) -> Tensor:
        return Tensor(other).__truediv__(self)

    def __neg__(self) -> Tensor:
        out = Tensor._wrap(-self.data, (self,), "neg")
        if out.requires_grad:
            out._backward = lambda: _accumulate(self, -_checked_grad(out))
        return out

    def __pow__(self, exponent: float) -> Tensor:
        out = Tensor._wrap(self.data**exponent, (self,), "pow")
        if out.requires_grad:
            out._backward = lambda: _accumulate(
                self, _checked_grad(out) * exponent * self.data ** (exponent - 1)
            )
        return out

    def __matmul__(self, other) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor._wrap(self.data @ other.data, (self, other), "matmul")
        if out.requires_grad:

            def _backward() -> None:
                grad = _checked_grad(out)
                grad_self = grad @ np.swapaxes(other.data, -1, -2)
                grad_other = np.swapaxes(self.data, -1, -2) @ grad
                _accumulate(self, _unbroadcast(grad_self, self.data.shape))
                _accumulate(other, _unbroadcast(grad_other, other.data.shape))

            out._backward = _backward
        return out

    # ---------------------------------------------------------- reductions
    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        out = Tensor._wrap(
            np.sum(self.data, axis=axis, keepdims=keepdims),  # type: ignore[call-overload]
            (self,),
            "sum",
        )
        if out.requires_grad:

            def _backward() -> None:
                grad = _checked_grad(out)
                if axis is not None and not keepdims:
                    grad = np.expand_dims(grad, axis if isinstance(axis, tuple) else (axis,))
                _accumulate(self, np.broadcast_to(grad, self.data.shape).copy())

            out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        count = (
            self.data.size
            if axis is None
            else int(
                np.prod(
                    [self.data.shape[a] for a in (axis if isinstance(axis, tuple) else (axis,))]
                )
            )
        )
        return self.sum(axis=axis, keepdims=keepdims) / float(count)

    def max(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        """Maximum reduction; ties split the incoming gradient evenly."""

        data = np.max(self.data, axis=axis, keepdims=keepdims)  # type: ignore[call-overload]
        out = Tensor._wrap(data, (self,), "max")
        if out.requires_grad:

            def _backward() -> None:
                grad = _checked_grad(out)
                if axis is not None and not keepdims:
                    grad = np.expand_dims(grad, axis)
                target = np.max(self.data, axis=axis, keepdims=True)
                mask = self.data == target
                count = mask.sum(axis=axis, keepdims=True) if axis is not None else mask.sum()
                _accumulate(self, np.broadcast_to(grad, self.data.shape) * mask / count)

            out._backward = _backward
        return out

    # --------------------------------------------------------- reshapes
    def reshape(self, *shape) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], tuple | list):
            shape = tuple(shape[0])
        out = Tensor._wrap(self.data.reshape(shape), (self,), "reshape")
        if out.requires_grad:
            out._backward = lambda: _accumulate(self, _checked_grad(out).reshape(self.data.shape))
        return out

    def transpose(self, *axes) -> Tensor:
        if not axes:
            axes = tuple(range(self.data.ndim - 1, -1, -1))
        elif len(axes) == 1 and isinstance(axes[0], tuple | list):
            axes = tuple(axes[0])
        out = Tensor._wrap(np.transpose(self.data, axes), (self,), "transpose")
        if out.requires_grad:
            inverse = np.argsort(axes)
            out._backward = lambda: _accumulate(self, np.transpose(_checked_grad(out), inverse))
        return out

    # ------------------------------------------------------ element-wise
    def exp(self) -> Tensor:
        out = Tensor._wrap(np.exp(self.data), (self,), "exp")
        if out.requires_grad:
            out._backward = lambda: _accumulate(self, _checked_grad(out) * out.data)
        return out

    def log(self) -> Tensor:
        out = Tensor._wrap(np.log(self.data), (self,), "log")
        if out.requires_grad:
            out._backward = lambda: _accumulate(self, _checked_grad(out) / self.data)
        return out

    def sqrt(self) -> Tensor:
        out = Tensor._wrap(np.sqrt(self.data), (self,), "sqrt")
        if out.requires_grad:
            out._backward = lambda: _accumulate(self, _checked_grad(out) / (2.0 * out.data))
        return out

    def abs(self) -> Tensor:
        out = Tensor._wrap(np.abs(self.data), (self,), "abs")
        if out.requires_grad:
            out._backward = lambda: _accumulate(self, _checked_grad(out) * np.sign(self.data))
        return out

    def clip(self, low: float, high: float) -> Tensor:
        out = Tensor._wrap(np.clip(self.data, low, high), (self,), "clip")
        if out.requires_grad:
            mask = (self.data >= low) & (self.data <= high)
            out._backward = lambda: _accumulate(self, _checked_grad(out) * mask)
        return out

    def relu(self) -> Tensor:
        out = Tensor._wrap(np.maximum(self.data, 0.0), (self,), "relu")
        if out.requires_grad:
            out._backward = lambda: _accumulate(self, _checked_grad(out) * (self.data > 0))
        return out

    def sigmoid(self) -> Tensor:
        data = np.empty_like(self.data)
        positive = self.data >= 0
        data[positive] = 1.0 / (1.0 + np.exp(-self.data[positive]))
        exp_x = np.exp(self.data[~positive])
        data[~positive] = exp_x / (1.0 + exp_x)
        out = Tensor._wrap(data, (self,), "sigmoid")
        if out.requires_grad:
            out._backward = lambda: _accumulate(
                self, _checked_grad(out) * out.data * (1.0 - out.data)
            )
        return out

    def tanh(self) -> Tensor:
        data = np.tanh(self.data)
        out = Tensor._wrap(data, (self,), "tanh")
        if out.requires_grad:
            out._backward = lambda: _accumulate(
                self, _checked_grad(out) * (1.0 - out.data * out.data)
            )
        return out

    # ------------------------------------------------------------- backward
    def __getitem__(self, index) -> Tensor:
        """Basic NumPy indexing with a scatter backward pass."""

        out = Tensor._wrap(np.asarray(self.data[index]), (self,), "getitem")
        if out.requires_grad:

            def _backward() -> None:
                gradient = np.zeros_like(self.data)
                gradient[index] += _checked_grad(out)
                _accumulate(self, gradient)

            out._backward = _backward
        return out

    @staticmethod
    def stack(tensors, axis: int = 0) -> Tensor:
        """Stack tensors along a new/existing axis with per-slice gradients."""

        items = list(tensors)
        if not items:
            raise ValueError("stack requires at least one tensor")
        data = np.stack([item.data for item in items], axis=axis)
        out = Tensor._wrap(data, tuple(items), "stack")
        if out.requires_grad:

            def _backward() -> None:
                for index, item in enumerate(items):
                    _accumulate(item, np.take(_checked_grad(out), index, axis=axis))

            out._backward = _backward
        return out

    # ------------------------------------------------------------- backward
    def backward(self) -> None:
        """Backpropagate from this (usually scalar) tensor."""

        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require gradients")
        topological: list[Tensor] = []
        visited: set[int] = set()

        def build(node: Tensor) -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for parent in node._prev:
                build(parent)
            topological.append(node)

        build(self)
        # Recompute intermediate gradients from scratch so repeated backward
        # calls accumulate only on leaf tensors, not on stale graph buffers.
        for node in topological:
            if node._prev:
                node.grad = None
        if self.grad is None:
            self.grad = np.ones_like(self.data)
        for node in reversed(topological):
            if node.grad is not None:
                node._backward()


class Parameter(Tensor):
    """A learnable tensor: value and gradient are stored separately."""

    __slots__ = ("name",)

    def __init__(self, data, name: str = "") -> None:
        super().__init__(data, requires_grad=True)
        self.name = name

    def __repr__(self) -> str:
        return f"Parameter(name={self.name!r}, shape={self.shape})"
