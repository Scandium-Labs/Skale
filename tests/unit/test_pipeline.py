"""Feature-pipeline tests, including leakage-safe fit/transform separation."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import Dataset, MinMaxScaler, Pipeline, StandardScaler
from research_workbench.exceptions import DataError


def make_dataset():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=5.0, scale=2.0, size=(100, 3))
    y = (X[:, 0] > 5).astype(int)
    return Dataset(X, y, feature_names=["a", "b", "c"], name="pipeline-data")


def test_pipeline_fits_on_train_and_transforms_test():
    data = make_dataset()
    train = data.subset(np.arange(70))
    test = data.subset(np.arange(70, 100))
    pipeline = Pipeline(StandardScaler(), MinMaxScaler()).fit(train)
    transformed = pipeline.transform(test)
    assert transformed.X.shape == (30, 3)
    assert np.array_equal(transformed.y, test.y)
    assert pipeline.n_features_in_ == 3
    assert pipeline.n_features_out_ == 3
    # Statistics come from the training split; test values are not refitted.
    scaler = pipeline.steps[0]
    assert np.allclose(scaler.mean_, train.X.mean(axis=0))


def test_pipeline_transform_does_not_refit():
    data = make_dataset()
    pipeline = Pipeline(StandardScaler()).fit(data.subset(np.arange(50)))
    first = pipeline.transform(data.subset(np.arange(50, 60))).X
    mean_before = pipeline.steps[0].mean_.copy()
    second = pipeline.transform(data.subset(np.arange(60, 70))).X
    assert np.allclose(pipeline.steps[0].mean_, mean_before)
    assert not np.allclose(first, second)


def test_pipeline_fit_transform():
    data = make_dataset()
    pipeline = Pipeline(StandardScaler())
    transformed = pipeline.fit_transform(data)
    assert transformed.X.shape == data.X.shape
    assert np.allclose(transformed.X.mean(axis=0), 0.0, atol=1e-10)


def test_pipeline_validation():
    data = make_dataset()
    with pytest.raises(ValueError):
        Pipeline()
    with pytest.raises(TypeError):
        Pipeline(object())
    pipeline = Pipeline(StandardScaler()).fit(data)
    with pytest.raises(DataError):
        pipeline.transform(Dataset(np.zeros((2, 4)), np.zeros(2)))
    with pytest.raises(TypeError):
        pipeline.fit(np.zeros((2, 3)))
