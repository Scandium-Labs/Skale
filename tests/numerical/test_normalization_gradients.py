"""Finite-difference checks for normalisation layers."""

from __future__ import annotations

import numpy as np

from skale.neural_networks import BatchNorm1d, LayerNorm, Tensor


def numeric_gradient(function, values, epsilon=1e-6):
    values = np.asarray(values, dtype=float).copy()
    gradient = np.zeros_like(values)
    for index in np.ndindex(values.shape):
        original = values[index]
        values[index] = original + epsilon
        plus = function(values)
        values[index] = original - epsilon
        minus = function(values)
        values[index] = original
        gradient[index] = (plus - minus) / (2 * epsilon)
    return gradient


def check_layer(layer, x_values, atol=1e-6):
    rng = np.random.default_rng(0)
    layer.weight.data = rng.normal(size=layer.weight.data.shape)
    layer.bias.data = rng.normal(size=layer.bias.data.shape)

    def loss_value(x_array, weight_array, bias_array):
        layer.weight.data = weight_array.copy()
        layer.bias.data = bias_array.copy()
        output = layer(Tensor(x_array))
        return float((output * output).sum().data)

    input_tensor = Tensor(x_values, requires_grad=True)
    output = layer(input_tensor)
    (output * output).sum().backward()
    analytic_x = input_tensor.grad.copy()
    analytic_weight = layer.weight.grad.copy()
    analytic_bias = layer.bias.grad.copy()

    numeric_x = numeric_gradient(
        lambda values: loss_value(values, layer.weight.data, layer.bias.data),
        x_values,
    )
    numeric_weight = numeric_gradient(
        lambda values: loss_value(x_values, values, layer.bias.data),
        layer.weight.data,
    )
    numeric_bias = numeric_gradient(
        lambda values: loss_value(x_values, layer.weight.data, values),
        layer.bias.data,
    )

    assert np.allclose(analytic_x, numeric_x, atol=atol)
    assert np.allclose(analytic_weight, numeric_weight, atol=atol)
    assert np.allclose(analytic_bias, numeric_bias, atol=atol)


def test_layer_norm_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    check_layer(LayerNorm(4), rng.normal(size=(3, 4)))


def test_batch_norm_gradients_match_finite_differences():
    rng = np.random.default_rng(2)
    check_layer(BatchNorm1d(4), rng.normal(size=(3, 4)))
