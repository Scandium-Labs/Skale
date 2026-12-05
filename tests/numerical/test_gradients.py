"""Numerical gradient checks and optimiser update tests."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.neural_networks import (
    SGD,
    Adam,
    AdamW,
    BCEWithLogitsLoss,
    CrossEntropyLoss,
    MSELoss,
    Parameter,
    Tensor,
    clip_grad_norm,
    softmax,
)


def numeric_gradient(loss_function, values, epsilon=1e-6):
    values = np.asarray(values, dtype=float).copy()
    gradient = np.zeros_like(values)
    for index in np.ndindex(values.shape):
        original = values[index]
        values[index] = original + epsilon
        plus = float(loss_function(values))
        values[index] = original - epsilon
        minus = float(loss_function(values))
        values[index] = original
        gradient[index] = (plus - minus) / (2 * epsilon)
    return gradient


def test_bce_with_logits_gradient():
    logits = np.array([[-2.0], [-0.5], [0.5], [2.0]])
    targets = np.array([[0.0], [1.0], [0.0], [1.0]])
    tensor = Tensor(logits.copy(), requires_grad=True)
    BCEWithLogitsLoss()(tensor, Tensor(targets)).backward()
    numeric = numeric_gradient(
        lambda values: BCEWithLogitsLoss()(Tensor(values), Tensor(targets)).data,
        logits,
    )
    assert np.allclose(tensor.grad, numeric, atol=1e-6)


def test_cross_entropy_gradient_integer_labels():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 3))
    labels = np.array([0, 2, 1, 2, 0])
    tensor = Tensor(logits.copy(), requires_grad=True)
    CrossEntropyLoss()(tensor, Tensor(labels.astype(float))).backward()
    numeric = numeric_gradient(
        lambda values: CrossEntropyLoss()(Tensor(values), Tensor(labels.astype(float))).data,
        logits,
    )
    assert np.allclose(tensor.grad, numeric, atol=1e-6)


def test_cross_entropy_gradient_one_hot():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(4, 3))
    one_hot = np.eye(3)[[0, 1, 2, 1]]
    tensor = Tensor(logits.copy(), requires_grad=True)
    CrossEntropyLoss()(tensor, Tensor(one_hot)).backward()
    numeric = numeric_gradient(
        lambda values: CrossEntropyLoss()(Tensor(values), Tensor(one_hot)).data,
        logits,
    )
    assert np.allclose(tensor.grad, numeric, atol=1e-6)


def test_softmax_is_stable_for_large_logits():
    probabilities = softmax(Tensor(np.array([[1000.0, 1001.0, 999.0]]))).data
    assert np.all(np.isfinite(probabilities))
    assert probabilities.sum() == pytest.approx(1.0)


def test_mse_gradient():
    predictions = np.array([[1.0], [2.0], [3.0]])
    targets = np.array([[0.0], [2.0], [5.0]])
    tensor = Tensor(predictions.copy(), requires_grad=True)
    MSELoss()(tensor, Tensor(targets)).backward()
    numeric = numeric_gradient(
        lambda values: MSELoss()(Tensor(values), Tensor(targets)).data, predictions
    )
    assert np.allclose(tensor.grad, numeric, atol=1e-6)


def test_sgd_update_equation():
    parameter = Parameter(np.array([1.0, 2.0]))
    parameter.grad = np.array([0.5, -0.5])
    SGD([parameter], learning_rate=0.1).step()
    assert np.allclose(parameter.data, [0.95, 2.05])


def test_adam_first_step_is_normalised():
    parameter = Parameter(np.array([1.0, 2.0]))
    parameter.grad = np.array([0.5, -0.5])
    Adam([parameter], learning_rate=0.1).step()
    assert np.allclose(parameter.data, [0.9, 2.1], atol=1e-7)


def test_adamw_decouples_weight_decay():
    parameter = Parameter(np.array([1.0]))
    parameter.grad = np.array([0.0])
    AdamW([parameter], learning_rate=0.1, weight_decay=0.5).step()
    # Decoupled decay: 1 − 0.1·0.5 = 0.95, then Adam sees a zero gradient.
    assert parameter.data[0] == pytest.approx(0.95)


def test_gradient_clipping_scales_all_parameters():
    first = Parameter(np.array([0.0, 0.0]))
    second = Parameter(np.array([0.0]))
    first.grad = np.array([3.0, 4.0])  # norm 5
    second.grad = np.array([0.0])
    total = clip_grad_norm([first, second], max_norm=1.0)
    assert total == pytest.approx(5.0)
    assert np.linalg.norm(first.grad) == pytest.approx(1.0)


def test_zero_gradient_is_untouched_by_clipping():
    parameter = Parameter(np.array([1.0]))
    parameter.grad = np.zeros(1)
    assert clip_grad_norm([parameter], 1.0) == 0.0
    assert np.all(parameter.grad == 0)
