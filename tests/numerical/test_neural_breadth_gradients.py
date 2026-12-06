"""Numerical and shape tests for embedding, convolution, pooling and attention."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.neural_networks import (
    Conv2D,
    Embedding,
    MaxPool2D,
    MultiHeadAttention,
    Tensor,
    scaled_dot_product_attention,
)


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


def test_embedding_lookup_and_scatter_gradient():
    layer = Embedding(num_embeddings=5, embedding_dim=3, seed=0)
    indices = Tensor(np.array([[0, 1], [1, 4]], dtype=float))
    output = layer(indices)
    assert output.shape == (2, 2, 3)
    output.sum().backward()
    assert layer.weight.grad is not None
    assert np.allclose(layer.weight.grad.sum(axis=1), [3.0, 6.0, 0.0, 0.0, 3.0])


def test_embedding_rejects_invalid_indices():
    layer = Embedding(3, 2, seed=0)
    with pytest.raises(ValueError):
        layer(Tensor(np.array([[0.0, 3.0]])))
    with pytest.raises(ValueError):
        layer(Tensor(np.array([[0.5]])))


def test_conv2d_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    layer = Conv2D(1, 2, kernel_size=3, padding=1, seed=1)
    x_values = rng.normal(size=(1, 1, 4, 4))

    def loss_value(x_array, weight_array, bias_array):
        layer.weight.data = weight_array.copy()
        if layer.bias is not None:
            layer.bias.data = bias_array.copy()
        output = layer(Tensor(x_array))
        return float((output * output).sum().data)

    layer.weight.data = layer.weight.data.copy()
    assert layer.bias is not None
    layer.bias.data = layer.bias.data.copy()
    output = layer(Tensor(x_values))
    (output * output).sum().backward()
    analytic_weight = layer.weight.grad.copy()
    analytic_bias = layer.bias.grad.copy()

    numeric_weight = numeric_gradient(
        lambda values: loss_value(x_values, values, layer.bias.data.copy()),
        layer.weight.data.copy(),
    )
    numeric_bias = numeric_gradient(
        lambda values: loss_value(x_values, layer.weight.data.copy(), values),
        layer.bias.data.copy(),
    )
    assert np.allclose(analytic_weight, numeric_weight, atol=1e-5)
    assert np.allclose(analytic_bias, numeric_bias, atol=1e-5)


def test_conv2d_output_shape():
    layer = Conv2D(3, 8, kernel_size=3, stride=2, padding=1, seed=0)
    assert layer.output_shape((2, 3, 9, 11)) == (2, 8, 5, 6)


def test_maxpool_forward_and_gradient_routing():
    values = np.arange(16.0).reshape(1, 1, 4, 4)
    x = Tensor(values.copy(), requires_grad=True)
    output = MaxPool2D(2)(x)
    assert np.allclose(output.data.reshape(-1), [5.0, 7.0, 13.0, 15.0])
    output.sum().backward()
    expected = np.zeros_like(values)
    expected.reshape(-1)[[5, 7, 13, 15]] = 1.0
    assert np.allclose(x.grad, expected)


def test_scaled_dot_product_attention_gradients():
    rng = np.random.default_rng(2)
    q_values = rng.normal(size=(2, 2, 3))
    k_values = rng.normal(size=(2, 2, 3))
    v_values = rng.normal(size=(2, 2, 3))

    def loss(q, k, v):
        return float(
            (scaled_dot_product_attention(Tensor(q), Tensor(k), Tensor(v)) ** 2).sum().data
        )

    q = Tensor(q_values.copy(), requires_grad=True)
    k = Tensor(k_values.copy(), requires_grad=True)
    v = Tensor(v_values.copy(), requires_grad=True)
    (scaled_dot_product_attention(q, k, v) ** 2).sum().backward()
    numeric_q = numeric_gradient(lambda array: loss(array, k_values, v_values), q_values)
    numeric_k = numeric_gradient(lambda array: loss(q_values, array, v_values), k_values)
    numeric_v = numeric_gradient(lambda array: loss(q_values, k_values, array), v_values)
    assert np.allclose(q.grad, numeric_q, atol=1e-5), "q"
    assert np.allclose(k.grad, numeric_k, atol=1e-5), "k"
    assert np.allclose(v.grad, numeric_v, atol=1e-5), "v"


def test_multihead_attention_shape_and_causal_mask():
    rng = np.random.default_rng(3)
    model = MultiHeadAttention(d_model=4, num_heads=2, seed=0)
    x_values = rng.normal(size=(2, 3, 4))
    output = model(Tensor(x_values))
    assert output.shape == (2, 3, 4)

    mask = np.triu(np.ones((3, 3)), k=1) * -1e9
    changed = x_values.copy()
    changed[:, 2, :] += 5.0
    first = model(Tensor(x_values), mask=mask).data
    second = model(Tensor(changed), mask=mask).data
    assert np.allclose(first[:, 0], second[:, 0])
    assert np.allclose(first[:, 1], second[:, 1])
    assert not np.allclose(first[:, 2], second[:, 2])


def test_attention_validation():
    with pytest.raises(ValueError):
        MultiHeadAttention(5, 2)
    with pytest.raises(ValueError):
        scaled_dot_product_attention(
            Tensor(np.zeros((2, 3))), Tensor(np.zeros((2, 4))), Tensor(np.zeros((2, 4)))
        )
