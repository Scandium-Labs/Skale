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


def test_batch_norm_running_stats_and_eval_mode():
    bn = BatchNorm1d(num_features=2, momentum=0.1)
    bn.train()

    # Initial state
    assert bn.num_batches_tracked == 0
    assert np.allclose(bn.running_mean, [0.0, 0.0])
    assert np.allclose(bn.running_var, [1.0, 1.0])

    # First batch in train mode
    x1 = Tensor(np.array([[2.0, 4.0], [4.0, 8.0]]))
    _ = bn(x1)

    assert bn.num_batches_tracked == 1
    assert np.allclose(bn.running_mean, [0.3, 0.6])
    assert np.allclose(bn.running_var, [1.0, 1.3])

    # Switch to eval mode
    bn.eval()
    tracked_before = bn.num_batches_tracked
    mean_before = bn.running_mean.copy()
    var_before = bn.running_var.copy()

    # Forward pass in eval mode
    x_test = Tensor(np.array([[10.0, 20.0]]))
    out_eval = bn(x_test)
    assert np.all(np.isfinite(out_eval.data))

    # Verify running stats do NOT mutate in eval mode
    assert bn.num_batches_tracked == tracked_before
    assert np.allclose(bn.running_mean, mean_before)
    assert np.allclose(bn.running_var, var_before)

    # Verify zero-variance batch produces finite outputs
    bn.train()
    x_zero_var = Tensor(np.array([[5.0, 5.0], [5.0, 5.0]]))
    out_zero_var = bn(x_zero_var)
    assert np.all(np.isfinite(out_zero_var.data))

