"""Integrated Gradients attribution tests."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.interpretability import IntegratedGradientsResult, integrated_gradients
from research_workbench.neural_networks import Dense, ReLU, Sequential


def linear_model():
    return Sequential([Dense(2, 1, bias=False, seed=0)])


def test_linear_attribution_has_exact_closed_form():
    model = linear_model()
    weights = model.layers[0].weight.data.ravel().copy()
    inputs = np.array([[2.0, 3.0], [1.0, -1.0]])
    result = integrated_gradients(model, inputs, baseline=0.0, steps=16)
    assert isinstance(result, IntegratedGradientsResult)
    assert result.attributions.shape == inputs.shape
    assert np.allclose(result.attributions, inputs * weights, atol=1e-10)
    assert abs(result.completeness_error) < 1e-10
    assert "completeness error" in result.completeness_summary()
    assert "feature 0" in result.summary()
    assert result.to_dict()["schema_version"] == 1


def test_integrated_gradients_is_deterministic():
    model = linear_model()
    inputs = np.random.default_rng(0).normal(size=(3, 2))
    first = integrated_gradients(model, inputs, baseline=0.5, steps=8)
    second = integrated_gradients(model, inputs, baseline=0.5, steps=8)
    assert np.allclose(first.attributions, second.attributions)
    assert first.completeness_error == pytest.approx(second.completeness_error)


def test_integrated_gradients_does_not_mutate_model_state():
    model = linear_model()
    inputs = np.random.default_rng(1).normal(size=(2, 2))
    model.layers[0].weight.grad = np.ones_like(model.layers[0].weight.data)
    before = model.state_dict()
    gradient_before = model.layers[0].weight.grad.copy()
    was_training = model.training
    integrated_gradients(model, inputs, baseline=0.0, steps=4)
    for name, value in before.items():
        assert np.array_equal(model.state_dict()[name], value)
    assert np.array_equal(model.layers[0].weight.grad, gradient_before)
    assert model.training == was_training


def test_attribution_for_multiclass_target():
    model = Sequential([Dense(3, 2, seed=0)])
    inputs = np.random.default_rng(2).normal(size=(2, 3))
    result = integrated_gradients(model, inputs, baseline=0.0, target=1, steps=8)
    assert result.attributions.shape == (2, 3)
    assert result.target == 1


def test_integrated_gradients_validation():
    model = linear_model()
    with pytest.raises(ValueError):
        integrated_gradients(model, np.zeros((1, 2)), steps=0)
    with pytest.raises(ValueError):
        integrated_gradients(model, np.zeros((1, 2)), target=5)
    with pytest.raises(ValueError):
        integrated_gradients(model, np.zeros((1, 2)), baseline=np.zeros((2, 2)))
    with pytest.raises(TypeError):
        integrated_gradients(object(), np.zeros((1, 2)))
    with pytest.raises(TypeError):
        integrated_gradients(lambda x: np.zeros((1, 1)), np.zeros((1, 2)))


def test_nonlinear_attribution_is_finite():
    model = Sequential([Dense(2, 4, seed=0), ReLU(), Dense(4, 1, seed=1)])
    inputs = np.random.default_rng(3).normal(size=(2, 2))
    result = integrated_gradients(model, inputs, baseline=0.0, steps=32)
    assert np.all(np.isfinite(result.attributions))
    assert np.isfinite(result.completeness_error)
    assert result.metadata == {}
