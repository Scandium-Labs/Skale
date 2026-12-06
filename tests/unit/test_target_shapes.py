"""Target/prediction shape policy and extreme-value loss behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import make_xor
from research_workbench.exceptions import DataError, ShapeError
from research_workbench.neural_networks import (
    Adam,
    BCELoss,
    BCEWithLogitsLoss,
    CrossEntropyLoss,
    Dense,
    HuberLoss,
    MAELoss,
    MSELoss,
    Sequential,
    Tensor,
    align_target,
    aligned_shape,
    prepare_targets,
)
from research_workbench.training import Trainer


@pytest.mark.parametrize(
    "prediction_shape,target_shape,expected",
    [
        ((4,), (4,), (4,)),
        ((4, 1), (4,), (4, 1)),
        ((4,), (4, 1), (4,)),
        ((4, 1), (4, 1), (4, 1)),
        ((4, 3), (4, 3), (4, 3)),
        ((), (), ()),
    ],
)
def test_aligned_shape_allowed(prediction_shape, target_shape, expected):
    assert aligned_shape(prediction_shape, target_shape) == expected


@pytest.mark.parametrize(
    "prediction_shape,target_shape",
    [
        ((4,), (3,)),
        ((4, 1), (3,)),
        ((4, 3), (4,)),
        ((4, 3), (4, 1)),
        ((4, 1, 1), (4, 1)),
        ((4,), (4, 2)),
    ],
)
def test_aligned_shape_rejected(prediction_shape, target_shape):
    with pytest.raises(ShapeError):
        aligned_shape(prediction_shape, target_shape)


def test_prepare_targets_and_align_target_agree():
    prediction = np.zeros((5, 1))
    target = np.arange(5.0)
    assert prepare_targets(prediction, target).shape == (5, 1)

    tensor_prediction = Tensor(prediction)
    tensor_target = Tensor(target)
    aligned = align_target(tensor_prediction, tensor_target)
    assert aligned.data.shape == (5, 1)


def test_mse_equivalent_across_allowed_conventions():
    target = np.array([[1.0], [0.0], [1.0], [0.0]])
    flat_prediction = np.array([0.2, 0.4, 0.9, -0.1])
    column_prediction = flat_prediction.reshape(-1, 1)
    flat_target = target.ravel()

    loss = MSELoss()
    value_flat = float(loss(Tensor(flat_prediction), Tensor(flat_target)).data)
    value_column = float(loss(Tensor(column_prediction), Tensor(flat_target)).data)
    value_column_target = float(loss(Tensor(column_prediction), Tensor(target)).data)
    value_promoted = float(loss(Tensor(flat_prediction), Tensor(target)).data)

    assert value_flat == pytest.approx(value_column)
    assert value_flat == pytest.approx(value_column_target)
    assert value_flat == pytest.approx(value_promoted)


def test_bce_equivalent_across_allowed_conventions():
    target = np.array([0.0, 1.0, 1.0])
    probabilities = np.array([0.1, 0.8, 0.6]).reshape(-1, 1)
    loss = BCELoss()
    flat = float(loss(Tensor(probabilities.ravel()), Tensor(target)).data)
    column = float(loss(Tensor(probabilities), Tensor(target)).data)
    assert flat == pytest.approx(column)


def test_incompatible_shapes_raise_in_losses():
    with pytest.raises(ShapeError):
        MSELoss()(Tensor(np.zeros((5, 2))), Tensor(np.zeros(5)))
    with pytest.raises(ShapeError):
        BCELoss()(Tensor(np.zeros((5, 2))), Tensor(np.zeros(5)))
    with pytest.raises(ShapeError):
        BCEWithLogitsLoss()(Tensor(np.zeros((5, 1))), Tensor(np.zeros(4)))
    with pytest.raises(ShapeError):
        HuberLoss()(Tensor(np.zeros((5, 2))), Tensor(np.zeros(5)))
    with pytest.raises(ShapeError):
        MAELoss()(Tensor(np.zeros((5, 2))), Tensor(np.zeros(5)))


def test_cross_entropy_integer_and_one_hot_agree():
    logits = np.array([[2.0, 0.5, -1.0], [0.1, 1.2, 0.3]])
    labels = np.array([0, 1])
    one_hot = np.eye(3)[labels]
    integer_loss = float(CrossEntropyLoss()(Tensor(logits), Tensor(labels.astype(float))).data)
    one_hot_loss = float(CrossEntropyLoss()(Tensor(logits), Tensor(one_hot)).data)
    assert integer_loss == pytest.approx(one_hot_loss)


def test_cross_entropy_label_batch_mismatch_raises():
    with pytest.raises(ShapeError):
        CrossEntropyLoss()(Tensor(np.zeros((4, 3))), Tensor(np.zeros(3)))


def test_trainer_accepts_partial_batch_and_batch_size_one():
    dataset = make_xor(n_samples=33, noise=0.02, seed=0)
    model = Sequential([Dense(2, 8, seed=0), Dense(8, 1, seed=1)])
    trainer = Trainer(model, Adam(model.parameters(), 0.01), BCEWithLogitsLoss(), seed=0)
    history = trainer.fit(dataset.X, dataset.y.astype(float), epochs=3, batch_size=8)
    assert history.n_epochs == 3
    assert np.isfinite(history.train_loss[-1])

    tiny = make_xor(n_samples=5, noise=0.0, seed=1)
    tiny_model = Sequential([Dense(2, 4, seed=0), Dense(4, 1, seed=1)])
    tiny_trainer = Trainer(tiny_model, Adam(tiny_model.parameters(), 0.01), BCEWithLogitsLoss())
    tiny_trainer.fit(tiny.X, tiny.y.astype(float), epochs=1, batch_size=1)


def test_trainer_multi_output_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    y = rng.normal(size=(20, 2))
    model = Sequential([Dense(3, 8, seed=0), Dense(8, 2, seed=1)])
    trainer = Trainer(model, Adam(model.parameters(), 0.01), MSELoss(), seed=0)
    history = trainer.fit(X, y, epochs=3, batch_size=4)
    assert np.isfinite(history.train_loss[-1])
    assert model.predict(X).shape == (20, 2)


def test_trainer_rejects_mismatched_row_counts():
    X = np.zeros((5, 2))
    y = np.zeros(4)
    model = Sequential([Dense(2, 1, seed=0)])
    with pytest.raises(DataError):
        Trainer(model, Adam(model.parameters(), 0.01), MSELoss()).fit(X, y)


def test_bce_with_logits_extreme_values_are_finite():
    logits = np.array([[-1000.0], [-100.0], [100.0], [1000.0]])
    targets = np.array([[0.0], [1.0], [0.0], [1.0]])
    tensor = Tensor(logits.copy(), requires_grad=True)
    loss = BCEWithLogitsLoss()(tensor, Tensor(targets))
    loss.backward()
    assert np.isfinite(float(loss.data))
    assert np.all(np.isfinite(tensor.grad))
    # Correct confident predictions have near-zero gradient.
    assert abs(float(tensor.grad[0, 0])) < 1e-6
    assert abs(float(tensor.grad[3, 0])) < 1e-6


def test_cross_entropy_extreme_logits_are_finite():
    logits = np.array([[1000.0, -1000.0, 0.0], [-1000.0, 1000.0, 0.0]])
    labels = np.array([0.0, 1.0])
    tensor = Tensor(logits.copy(), requires_grad=True)
    loss = CrossEntropyLoss()(tensor, Tensor(labels))
    loss.backward()
    assert np.isfinite(float(loss.data))
    assert np.all(np.isfinite(tensor.grad))
    assert float(loss.data) < 1e-6
