"""Additional autograd property and broadcast tests (1.7.0)."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from research_workbench.neural_networks import Tensor, no_grad


@given(st.integers(1, 6), st.integers(1, 6))
@settings(max_examples=30)
def test_broadcast_binary_gradients(rows, cols):
    left = Tensor(np.ones((rows, 1)), requires_grad=True)
    right = Tensor(np.ones((1, cols)), requires_grad=True)
    ((left * right).sum()).backward()
    assert left.grad.shape == (rows, 1)
    assert right.grad.shape == (1, cols)
    assert np.allclose(left.grad, cols)
    assert np.allclose(right.grad, rows)


def test_batched_matmul_gradient_shapes():
    rng = np.random.default_rng(0)
    a = Tensor(rng.normal(size=(2, 3, 4)), requires_grad=True)
    b = Tensor(rng.normal(size=(4, 5)), requires_grad=True)
    out = a @ b
    assert out.shape == (2, 3, 5)
    out.sum().backward()
    assert a.grad.shape == (2, 3, 4)
    assert b.grad.shape == (4, 5)


def test_sum_mean_axis_gradients():
    values = np.arange(24.0).reshape(2, 3, 4)
    x = Tensor(values.copy(), requires_grad=True)
    x.sum(axis=1).mean().backward()
    assert x.grad.shape == values.shape
    assert np.allclose(x.grad, 1.0 / 8.0)


def test_stack_and_getitem_gradients():
    a = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    b = Tensor(np.array([3.0, 4.0]), requires_grad=True)
    stacked = Tensor.stack([a, b], axis=0)
    stacked[:, 0].sum().backward()
    assert np.allclose(a.grad, [1.0, 0.0])
    assert np.allclose(b.grad, [1.0, 0.0])


def test_no_grad_prevents_graph_and_backward():
    with no_grad():
        x = Tensor([1.0], requires_grad=True)
        y = (x * 2).sum()
        assert not y.requires_grad
        assert y._prev == ()
