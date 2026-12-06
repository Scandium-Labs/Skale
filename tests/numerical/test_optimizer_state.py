"""Optimiser state isolation, reset semantics and update edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.neural_networks import (
    SGD,
    AdaGrad,
    Adam,
    AdamW,
    Momentum,
    Parameter,
    RMSProp,
)


def parameter(value=1.0) -> Parameter:
    return Parameter(np.array([value, value]))


def test_sgd_rejects_invalid_learning_rate():
    with pytest.raises(ValueError):
        SGD([parameter()], learning_rate=0)
    with pytest.raises(ValueError):
        SGD([parameter()], learning_rate=-0.1)


def test_zero_gradient_leaves_parameter_unchanged():
    # AdamW is excluded: decoupled weight decay intentionally moves weights even
    # when the gradient is zero (covered by test_adamw_decouples_weight_decay).
    for optimizer_class in (SGD, Momentum, AdaGrad, RMSProp, Adam):
        p = parameter()
        before = p.data.copy()
        optimizer = optimizer_class([p], learning_rate=0.1)
        p.grad = np.zeros_like(p.data)
        optimizer.step()
        assert np.allclose(p.data, before), optimizer_class.__name__


def test_adam_state_is_local_to_each_optimizer_instance():
    first = parameter(1.0)
    second = parameter(1.0)
    first_optimizer = Adam([first], learning_rate=0.1)
    second_optimizer = Adam([second], learning_rate=0.1)

    first.grad = np.array([1.0, -1.0])
    first_optimizer.step()

    # The second optimiser has never stepped: its moments must still be zero.
    assert second_optimizer.t == 0
    assert all(np.all(array == 0) for array in second_optimizer.first)
    assert all(np.all(array == 0) for array in second_optimizer.second)
    assert np.allclose(second.data, [1.0, 1.0])

    second.grad = np.array([1.0, -1.0])
    second_optimizer.step()
    assert np.allclose(first.data, second.data)


def test_adam_reset_reproduces_first_step():
    fresh_parameter = parameter(1.0)
    fresh_optimizer = Adam([fresh_parameter], learning_rate=0.1)
    fresh_parameter.grad = np.array([0.5, -0.5])
    fresh_optimizer.step()

    reused_parameter = parameter(1.0)
    reused_optimizer = Adam([reused_parameter], learning_rate=0.1)
    for gradient in ([2.0, 2.0], [-1.0, 3.0], [0.1, -0.1]):
        reused_parameter.grad = np.array(gradient)
        reused_optimizer.step()
    reused_optimizer.reset_state()
    assert reused_optimizer.t == 0
    reused_parameter.data = np.array([1.0, 1.0])
    reused_parameter.grad = np.array([0.5, -0.5])
    reused_optimizer.step()

    assert np.allclose(reused_parameter.data, fresh_parameter.data, atol=1e-12)


@pytest.mark.parametrize("optimizer_class", [SGD, Momentum, AdaGrad, RMSProp, Adam, AdamW])
def test_reset_state_clears_every_accumulator(optimizer_class):
    p = parameter()
    optimizer = optimizer_class([p], learning_rate=0.01)
    p.grad = np.array([1.0, 1.0])
    optimizer.step()
    optimizer.reset_state()
    if hasattr(optimizer, "velocity"):
        assert all(np.all(array == 0) for array in optimizer.velocity)
    if hasattr(optimizer, "accumulator"):
        assert all(np.all(array == 0) for array in optimizer.accumulator)
    if hasattr(optimizer, "first"):
        assert all(np.all(array == 0) for array in optimizer.first)
        assert optimizer.t == 0


def test_momentum_velocity_reset():
    p = parameter()
    optimizer = Momentum([p], learning_rate=0.1, momentum=0.9)
    p.grad = np.array([1.0, 1.0])
    optimizer.step()
    assert np.any(optimizer.velocity[0] != 0)
    optimizer.reset_state()
    assert np.all(optimizer.velocity[0] == 0)


def test_optimizer_steps_are_deterministic():
    first = parameter(2.0)
    second = parameter(2.0)
    first_optimizer = Adam([first], learning_rate=0.05)
    second_optimizer = Adam([second], learning_rate=0.05)
    for _ in range(5):
        first.grad = np.array([1.0, -2.0])
        second.grad = np.array([1.0, -2.0])
        first_optimizer.step()
        second_optimizer.step()
    assert np.allclose(first.data, second.data)
