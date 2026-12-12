"""Hand-calculated optimizer updates, independent of the implementation."""

from __future__ import annotations

import numpy as np
import pytest

from skale.neural_networks import AdaGrad, Adam, AdamW, Momentum, Parameter, RMSProp

GRADIENTS = [
    np.array([1.0, -2.0]),
    np.array([-0.5, 0.25]),
    np.array([2.0, 1.0]),
    np.array([0.1, -0.3]),
]


def parameter(value=(1.0, -2.0)) -> Parameter:
    return Parameter(np.asarray(value, dtype=float))


def test_momentum_matches_hand_calculation():
    p = parameter()
    optimizer = Momentum([p], learning_rate=0.1, momentum=0.9)
    velocity = np.zeros_like(p.data)
    expected = p.data.copy()
    for gradient in GRADIENTS:
        velocity = 0.9 * velocity + gradient
        expected = expected - 0.1 * velocity
        p.grad = gradient.copy()
        optimizer.step()
    assert np.allclose(p.data, expected, atol=1e-12)


def test_adagrad_matches_hand_calculation():
    p = parameter()
    optimizer = AdaGrad([p], learning_rate=0.1, eps=1e-8)
    accumulator = np.zeros_like(p.data)
    expected = p.data.copy()
    for gradient in GRADIENTS:
        accumulator = accumulator + gradient * gradient
        expected = expected - 0.1 * gradient / (np.sqrt(accumulator) + 1e-8)
        p.grad = gradient.copy()
        optimizer.step()
    assert np.allclose(p.data, expected, atol=1e-12)


def test_rmsprop_matches_hand_calculation():
    p = parameter()
    optimizer = RMSProp([p], learning_rate=0.01, beta=0.9, eps=1e-8)
    accumulator = np.zeros_like(p.data)
    expected = p.data.copy()
    for gradient in GRADIENTS:
        accumulator = 0.9 * accumulator + 0.1 * gradient * gradient
        expected = expected - 0.01 * gradient / (np.sqrt(accumulator) + 1e-8)
        p.grad = gradient.copy()
        optimizer.step()
    assert np.allclose(p.data, expected, atol=1e-12)


def test_adam_matches_hand_calculation_with_bias_correction():
    p = parameter()
    optimizer = Adam([p], learning_rate=0.01, beta1=0.9, beta2=0.999, eps=1e-8)
    first = np.zeros_like(p.data)
    second = np.zeros_like(p.data)
    expected = p.data.copy()
    for step, gradient in enumerate(GRADIENTS, start=1):
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient * gradient
        m_hat = first / (1.0 - 0.9**step)
        v_hat = second / (1.0 - 0.999**step)
        expected = expected - 0.01 * m_hat / (np.sqrt(v_hat) + 1e-8)
        p.grad = gradient.copy()
        optimizer.step()
    assert np.allclose(p.data, expected, atol=1e-12)


def test_adamw_decoupled_decay_matches_hand_calculation():
    p = parameter()
    optimizer = AdamW(
        [p],
        learning_rate=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.1,
    )
    first = np.zeros_like(p.data)
    second = np.zeros_like(p.data)
    expected = p.data.copy()
    for step, gradient in enumerate(GRADIENTS, start=1):
        expected = expected - 0.01 * 0.1 * expected
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient * gradient
        m_hat = first / (1.0 - 0.9**step)
        v_hat = second / (1.0 - 0.999**step)
        expected = expected - 0.01 * m_hat / (np.sqrt(v_hat) + 1e-8)
        p.grad = gradient.copy()
        optimizer.step()
    assert np.allclose(p.data, expected, atol=1e-12)


def test_sgd_weight_decay_matches_hand_calculation():
    p = parameter()
    optimizer = Momentum([p], learning_rate=0.1, momentum=0.0, weight_decay=0.05)
    expected = p.data.copy()
    for gradient in GRADIENTS:
        effective = gradient + 0.05 * expected
        expected = expected - 0.1 * effective
        p.grad = gradient.copy()
        optimizer.step()
    assert np.allclose(p.data, expected, atol=1e-12)


@pytest.mark.parametrize("optimizer_class", [AdaGrad, RMSProp, Adam, AdamW])
def test_reset_reproduces_a_fresh_optimizer(optimizer_class):
    first = parameter()
    fresh = optimizer_class([first], learning_rate=0.01)
    first.grad = GRADIENTS[0].copy()
    fresh.step()
    fresh_value = first.data.copy()

    second = parameter()
    reused = optimizer_class([second], learning_rate=0.01)
    for gradient in GRADIENTS[:3]:
        second.grad = gradient.copy()
        reused.step()
    reused.reset_state()
    second.data = np.array([1.0, -2.0])
    second.grad = GRADIENTS[0].copy()
    reused.step()
    assert np.allclose(second.data, fresh_value, atol=1e-12)
