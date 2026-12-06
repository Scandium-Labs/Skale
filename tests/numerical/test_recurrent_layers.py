"""Tests for vanilla RNN, GRU and LSTM sequence layers."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.neural_networks import RNN, Tensor


@pytest.mark.parametrize("cell", ["rnn", "gru", "lstm"])
def test_recurrent_shapes_and_gradients(cell):
    rng = np.random.default_rng(0)
    model = RNN(input_size=4, hidden_size=6, cell=cell, seed=0)
    x = Tensor(rng.normal(size=(2, 3, 4)), requires_grad=True)
    output, state = model(x)
    assert output.shape == (2, 3, 6)
    output.sum().backward()
    assert x.grad is not None and np.all(np.isfinite(x.grad))
    if cell == "lstm":
        hidden, cell_state = state
        assert hidden.shape == (2, 6)
        assert cell_state.shape == (2, 6)
    else:
        assert state.shape == (2, 6)
    for _, parameter in model.named_parameters():
        assert parameter.grad is not None
        assert np.all(np.isfinite(parameter.grad))


def test_recurrent_final_state_only():
    model = RNN(3, 5, cell="gru", return_sequences=False, seed=1)
    output, state = model(Tensor(np.zeros((2, 4, 3))))
    assert output.shape == (2, 5)
    assert state.shape == (2, 5)


def test_recurrent_reproducible():
    first = RNN(3, 4, cell="lstm", seed=2)
    second = RNN(3, 4, cell="lstm", seed=2)
    x = Tensor(np.random.default_rng(0).normal(size=(2, 3, 3)))
    first_out, _ = first(x)
    second_out, _ = second(x)
    assert np.allclose(first_out.data, second_out.data)


def test_recurrent_initial_state():
    model = RNN(2, 3, cell="rnn", seed=0)
    x = Tensor(np.zeros((1, 2, 2)))
    initial = Tensor(np.ones((1, 3)))
    output, _ = model(x, initial_state=initial)
    assert output.shape == (1, 2, 3)


def test_recurrent_validation():
    with pytest.raises(ValueError):
        RNN(2, 3, cell="transformer")
    with pytest.raises(ValueError):
        RNN(2, 3).forward(Tensor(np.zeros((2, 3))))


def test_rnn_cell_gradient_matches_finite_difference():
    from research_workbench.neural_networks import RNNCell

    rng = np.random.default_rng(3)
    layer = RNNCell(2, 3, seed=0)
    x_values = rng.normal(size=(2, 2))
    h_values = rng.normal(size=(2, 3))

    def loss(x_array, weight_array):
        layer.input_proj.weight.data = weight_array.copy()
        return float((layer(Tensor(x_array), Tensor(h_values)) ** 2).sum().data)

    layer.input_proj.weight.data = layer.input_proj.weight.data.copy()
    (layer(Tensor(x_values), Tensor(h_values)) ** 2).sum().backward()
    analytic = layer.input_proj.weight.grad.copy()
    weights = layer.input_proj.weight.data.copy()
    numeric = np.zeros_like(weights)
    epsilon = 1e-6
    for index in np.ndindex(weights.shape):
        original = weights[index]
        weights[index] = original + epsilon
        plus = loss(x_values, weights)
        weights[index] = original - epsilon
        minus = loss(x_values, weights)
        weights[index] = original
        numeric[index] = (plus - minus) / (2 * epsilon)
    assert np.allclose(analytic, numeric, atol=1e-5)
