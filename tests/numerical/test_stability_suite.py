"""Numerical stability and edge-case suite (1.7.0)."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import Dataset, MinMaxScaler, StandardScaler
from research_workbench.evaluation import ClassificationEvaluator, r2_score
from research_workbench.exceptions import DataError
from research_workbench.math_engine import condition_number, logsumexp, softmax
from research_workbench.math_engine.numerical import stable_sigmoid
from research_workbench.neural_networks import RNN, Tensor, scaled_dot_product_attention


def test_softmax_and_logsumexp_with_large_offsets():
    logits = np.array([[1e6, 1e6 + 1, 1e6 + 2], [-1e6, -1e6 + 1, -1e6 + 2]])
    probabilities = softmax(logits)
    assert np.all(np.isfinite(probabilities))
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.isfinite(float(logsumexp(logits[0])))


def test_sigmoid_extremes():
    values = stable_sigmoid(np.array([-1e6, -100, 0, 100, 1e6]))
    assert np.isfinite(values).all()
    assert values[0] == 0.0 and values[-1] == 1.0


def test_ill_conditioned_and_singular_matrices():
    assert np.isinf(condition_number(np.zeros((2, 2))))
    ill = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-12]])
    assert condition_number(ill) > 1e10


def test_scalers_handle_zero_variance_columns():
    X = np.column_stack([np.ones(10), np.arange(10.0)])
    scaler = StandardScaler().fit(X)
    assert scaler.scale_[0] == 1.0
    transformed = scaler.transform(X)
    assert np.all(np.isfinite(transformed))
    minmax = MinMaxScaler().fit(X)
    assert np.allclose(minmax.transform(X)[:, 0], 0.0)


def test_constant_target_and_single_class():
    assert r2_score([2.0, 2.0], [2.0, 2.0]) == 1.0
    assert r2_score([2.0, 2.0], [1.0, 3.0]) == 0.0
    result = ClassificationEvaluator().evaluate([1, 1, 1], [1, 1, 1])
    assert result["accuracy"] == 1.0
    assert any("one class" in warning for warning in result.warnings)


def test_dataset_rejects_non_finite_and_empty_evaluation():
    with pytest.raises(DataError):
        Dataset(np.array([[1.0, np.nan]]))
    with pytest.raises(ValueError):
        ClassificationEvaluator().evaluate([], [])


def test_attention_with_fully_masked_query_raises():
    query = Tensor(np.zeros((1, 2, 4)))
    key = Tensor(np.zeros((1, 3, 4)))
    value = Tensor(np.zeros((1, 3, 4)))
    mask = np.full((2, 3), -np.inf)
    with pytest.raises(ValueError, match="masks every key"):
        scaled_dot_product_attention(query, key, value, mask=mask)


def test_attention_partial_mask_is_finite():
    query = Tensor(np.random.default_rng(0).normal(size=(1, 2, 4)))
    key = Tensor(np.random.default_rng(1).normal(size=(1, 3, 4)))
    value = Tensor(np.random.default_rng(2).normal(size=(1, 3, 4)))
    mask = np.triu(np.ones((2, 3)) * -np.inf, k=1)
    output = scaled_dot_product_attention(query, key, value, mask=mask)
    assert np.all(np.isfinite(output.data))


def test_long_recurrent_sequence_remains_finite():
    model = RNN(3, 4, cell="lstm", seed=0)
    x = Tensor(np.random.default_rng(0).normal(size=(1, 25, 3)))
    output, _ = model(x)
    assert np.all(np.isfinite(output.data))
