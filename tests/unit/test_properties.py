"""Property-based invariants for numerical and shape behaviour."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from research_workbench.math_engine.numerical import logsumexp, softmax, stable_sigmoid
from research_workbench.neural_networks import Tensor, aligned_shape


@given(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False))
@settings(max_examples=100)
def test_sigmoid_is_bounded_and_finite(value):
    result = float(stable_sigmoid(value))
    assert 0.0 <= result <= 1.0
    assert np.isfinite(result)


@given(st.lists(st.floats(min_value=-50, max_value=50), min_size=1, max_size=12))
@settings(max_examples=100)
def test_softmax_is_a_distribution(values):
    probabilities = softmax(np.asarray(values))
    assert np.all(probabilities >= 0.0)
    assert np.all(np.isfinite(probabilities))
    assert float(probabilities.sum()) == pytest.approx(1.0, abs=1e-10)


@given(st.lists(st.floats(min_value=-50, max_value=50), min_size=1, max_size=12))
@settings(max_examples=100)
def test_logsumexp_matches_naive_for_small_values(values):
    array = np.asarray(values)
    assert float(logsumexp(array)) == pytest.approx(float(np.log(np.sum(np.exp(array)))), abs=1e-10)


@given(st.integers(min_value=1, max_value=8))
@settings(max_examples=50)
def test_shape_policy_promotes_single_output_targets(n):
    assert aligned_shape((n, 1), (n,)) == (n, 1)
    assert aligned_shape((n,), (n, 1)) == (n,)
    assert aligned_shape((n,), (n,)) == (n,)


@given(
    st.integers(min_value=1, max_value=6),
    st.integers(min_value=1, max_value=6),
)
@settings(max_examples=50)
def test_broadcast_addition_gradient_shapes(rows, cols):
    left = Tensor(np.ones((rows, 1)), requires_grad=True)
    right = Tensor(np.ones((1, cols)), requires_grad=True)
    (left + right).sum().backward()
    assert left.grad.shape == (rows, 1)
    assert right.grad.shape == (1, cols)
    assert np.allclose(left.grad, cols)
    assert np.allclose(right.grad, rows)
