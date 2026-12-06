"""Unit tests and finite-difference checks for the autograd tensor."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.neural_networks import (
    Dense,
    MSELoss,
    ReLU,
    Sequential,
    Tensor,
    no_grad,
    topological_order,
)
from research_workbench.neural_networks.graph import graph_description as describe
from research_workbench.neural_networks.tensor import Parameter


def numeric_gradient(function, array, epsilon=1e-6):
    array = np.asarray(array, dtype=float)
    gradient = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        array[index] = original + epsilon
        plus = function(array)
        array[index] = original - epsilon
        minus = function(array)
        array[index] = original
        gradient[index] = (plus - minus) / (2 * epsilon)
    return gradient


@pytest.mark.parametrize(
    "expression",
    [
        lambda x: (x + 3.0) * 2.0,
        lambda x: x * x * x - x,
        lambda x: (x / (x + 1.0)).sum(),
        lambda x: x.exp().sum(),
        lambda x: (x.abs() + 1.0).log().sum(),
        lambda x: x.tanh().sum(),
        lambda x: x.sigmoid().sum(),
        lambda x: x.relu().sum(),
        lambda x: (x * x).mean(),
    ],
)
def test_elementwise_gradients_match_finite_differences(expression):
    values = np.array([0.3, -1.2, 2.5, -0.7])
    tensor = Tensor(values.copy(), requires_grad=True)
    output = expression(tensor)
    output.backward()
    numeric = numeric_gradient(
        lambda array: float(expression(Tensor(array)).sum().data), values.copy()
    )
    assert np.allclose(tensor.grad, numeric, atol=1e-5)


def test_broadcasting_gradient_is_summed():
    a = Tensor([[1.0], [2.0]], requires_grad=True)
    b = Tensor([3.0, 4.0, 5.0], requires_grad=True)
    out = (a + b).sum()
    out.backward()
    assert np.allclose(a.grad, [[3.0], [3.0]])
    assert np.allclose(b.grad, [2.0, 2.0, 2.0])


def test_matmul_gradients():
    rng = np.random.default_rng(0)
    a_values = rng.normal(size=(3, 4))
    b_values = rng.normal(size=(4, 2))
    a = Tensor(a_values.copy(), requires_grad=True)
    b = Tensor(b_values.copy(), requires_grad=True)
    (a @ b).sum().backward()
    assert np.allclose(a.grad, np.ones((3, 2)) @ b_values.T)
    assert np.allclose(b.grad, a_values.T @ np.ones((3, 2)))


def test_reshape_transpose_mean():
    values = np.arange(6.0).reshape(2, 3)
    tensor = Tensor(values.copy(), requires_grad=True)
    output = tensor.transpose().reshape(6).mean()
    output.backward()
    assert tensor.grad.shape == (2, 3)
    assert np.allclose(tensor.grad, np.ones((2, 3)) / 6.0)


def test_graph_recorded_topologically():
    x = Tensor([2.0], requires_grad=True)
    y = (x * 3.0 + 1.0).tanh()
    order = topological_order(y)
    assert order[-1] is y
    described = describe(y)
    assert described[-1]["operation"] == "tanh"
    assert all("id" in node and "shape" in node for node in described)


def test_no_grad_disables_graph():
    with no_grad():
        x = Tensor([2.0], requires_grad=True)
        y = x * 2.0
        assert not y.requires_grad
        assert y._prev == ()


def test_parameter_gradient_separate_from_value():
    parameter = Parameter(np.array([1.0, 2.0]), name="theta")
    (parameter * parameter).sum().backward()
    assert np.allclose(parameter.data, [1.0, 2.0])
    assert np.allclose(parameter.grad, [2.0, 4.0])


def test_mlp_gradients_match_finite_differences():
    model = Sequential([Dense(2, 4, seed=1), ReLU(), Dense(4, 1, seed=2)])
    rng = np.random.default_rng(3)
    X = rng.normal(size=(5, 2))
    y = rng.normal(size=(5, 1))
    loss_function = MSELoss()

    def loss_value():
        return float(loss_function(model(Tensor(X)), Tensor(y)).data)

    model.zero_grad()
    loss_function(model(Tensor(X)), Tensor(y)).backward()
    for name, parameter in model.named_parameters():
        analytic = parameter.grad.copy()
        flat = parameter.data.reshape(-1)
        numeric = np.zeros_like(flat)
        epsilon = 1e-6
        for index in range(flat.size):
            original = flat[index]
            flat[index] = original + epsilon
            plus = loss_value()
            flat[index] = original - epsilon
            minus = loss_value()
            flat[index] = original
            numeric[index] = (plus - minus) / (2 * epsilon)
        assert np.allclose(analytic, numeric.reshape(parameter.data.shape), atol=1e-5), name


def test_summary_reports_parameter_count():
    model = Sequential([Dense(10, 64), ReLU(), Dense(64, 32), ReLU(), Dense(32, 1)])
    text = model.summary(input_shape=(None, 10))
    assert "Total parameters: 2817" in text
    assert model.n_parameters == 2817


def test_state_dict_roundtrip():
    model = Sequential([Dense(2, 3, seed=0), Dense(3, 1, seed=1)])
    state = model.state_dict()
    model2 = Sequential([Dense(2, 3, seed=9), Dense(3, 1, seed=9)])
    model2.load_state_dict(state)
    X = np.random.default_rng(0).normal(size=(4, 2))
    assert np.allclose(model.predict(X), model2.predict(X))


def test_max_reduction_splits_gradient_on_ties():
    tensor = Tensor(np.array([1.0, 3.0, 3.0, 2.0]), requires_grad=True)
    tensor.max().backward()
    assert np.allclose(tensor.grad, [0.0, 0.5, 0.5, 0.0])


def test_clip_masks_outside_gradient():
    tensor = Tensor(np.array([-2.0, -0.5, 0.5, 2.0]), requires_grad=True)
    tensor.clip(-1.0, 1.0).sum().backward()
    assert np.allclose(tensor.grad, [0.0, 1.0, 1.0, 0.0])


def test_repeated_use_accumulates_gradient():
    x = Tensor(np.array([2.0, -1.0]), requires_grad=True)
    (x * x + x).sum().backward()
    assert np.allclose(x.grad, 2 * x.data + 1)


def test_repeated_backward_accumulates_by_design():
    """Calling backward twice adds gradients; callers must zero them between steps."""

    x = Tensor(np.array([2.0]), requires_grad=True)
    y = (x * x).sum()
    y.backward()
    first = x.grad.copy()
    y.backward()
    assert np.allclose(first, [4.0])
    assert np.allclose(x.grad, [8.0])


def test_scalar_tensor_operations():
    x = Tensor(2.0, requires_grad=True)
    y = (x * 3.0 + 1.0) ** 2
    y.backward()
    assert y.data.shape == ()
    assert x.grad == pytest.approx(42.0)
