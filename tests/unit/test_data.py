"""Unit tests for the data engine."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import (
    Dataset,
    KFold,
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
    class_balance,
    leakage_report,
    make_blobs,
    make_circles,
    make_imbalanced,
    make_moons,
    make_regression,
    make_xor,
    stratified_split,
    train_test_split,
    validate_dataset,
)
from research_workbench.exceptions import DataError


def test_dataset_validates_shapes():
    with pytest.raises(DataError):
        Dataset(np.zeros((5, 3)), np.zeros(4))
    with pytest.raises(DataError):
        Dataset(np.zeros((5, 2, 2)))
    with pytest.raises(DataError):
        Dataset(np.array([[1.0, np.nan]]))


def test_synthetic_shapes_and_labels():
    for factory in (make_blobs, make_moons, make_circles, make_xor, make_imbalanced):
        dataset = factory(n_samples=100, seed=0)
        assert dataset.X.shape == (100, 2)
        assert dataset.y is not None
        assert dataset.y.shape == (100,)
        assert len(dataset) == 100
    regression = make_regression(n_samples=50, n_features=3, seed=0)
    assert regression.X.shape == (50, 3)
    assert regression.y.shape == (50,)


def test_stratified_split_preserves_prior():
    dataset = make_blobs(n_samples=400, centers=3, seed=1)
    train, test = stratified_split(dataset, test_size=0.25, seed=1)
    assert train.n_samples + test.n_samples == 400
    assert set(np.unique(train.y)) == set(np.unique(test.y))
    for label in np.unique(dataset.y):
        overall = np.mean(dataset.y == label)
        in_train = np.mean(train.y == label)
        assert abs(overall - in_train) < 0.05


def test_train_test_split_is_reproducible():
    dataset = make_regression(n_samples=100, seed=3)
    a_train, a_test = train_test_split(dataset, 0.2, seed=7)
    b_train, b_test = train_test_split(dataset, 0.2, seed=7)
    assert np.allclose(a_train.X, b_train.X)
    assert np.allclose(a_test.X, b_test.X)


def test_standard_scaler_uses_train_statistics():
    train = np.array([[0.0], [2.0]])
    test = np.array([[10.0]])
    scaler = StandardScaler().fit(train)
    assert scaler.mean_[0] == pytest.approx(1.0)
    assert scaler.transform(train).mean() == pytest.approx(0.0)
    transformed = scaler.transform(test)
    # Test point is far outside the training range on purpose.
    assert transformed[0, 0] > 1.0
    assert np.allclose(scaler.inverse_transform(transformed), test)


def test_minmax_scaler():
    scaler = MinMaxScaler().fit(np.array([[1.0], [3.0], [5.0]]))
    assert np.allclose(scaler.transform(np.array([[1.0], [3.0], [5.0]])).ravel(), [0, 0.5, 1])


def test_one_hot_encoder_roundtrip():
    encoder = OneHotEncoder().fit(np.array([0, 2, 1]))
    encoded = encoder.transform(np.array([2, 0]))
    assert np.allclose(encoded, [[0, 0, 1], [1, 0, 0]])
    assert list(encoder.inverse_transform(encoded)) == [2, 0]


def test_validation_and_leakage():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y = np.array([0, 1, 0])
    assert validate_dataset(X, y).ok
    report = leakage_report(X, X)
    assert report["leakage_detected"]
    assert leakage_report(X, np.array([[9.0, 9.0]]))["overlapping_rows"] == 0


def test_class_balance():
    balance = class_balance(np.array([0, 0, 0, 1]))
    assert balance[0] == pytest.approx(0.75)
    assert balance[1] == pytest.approx(0.25)


def test_kfold_covers_every_sample_once():
    dataset = make_regression(n_samples=97, seed=0)
    folds = list(KFold(n_splits=5, seed=0).split(dataset))
    assert len(folds) == 5
    test_indices = np.concatenate([fold[1].X[:, 0] for fold in folds])
    assert len(test_indices) == 97
    assert len(np.unique(test_indices)) == 97


def test_invalid_split_arguments():
    dataset = make_regression(n_samples=10, seed=0)
    with pytest.raises(DataError):
        train_test_split(dataset, test_size=1.5)


def test_load_csv_validation(tmp_path):
    from research_workbench.data.loaders import from_arrays, load_csv

    # Test missing file
    with pytest.raises(DataError, match="file not found"):
        load_csv(tmp_path / "nonexistent.csv")

    # Test valid CSV loading with target
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("f1,f2,target\n1.0,2.0,0\n3.0,4.0,1\n", encoding="utf-8")
    ds = load_csv(csv_file, target="target")
    assert ds.X.shape == (2, 2)
    assert np.array_equal(ds.y, [0, 1])

    # Test target column not found
    with pytest.raises(DataError, match="target column not found"):
        load_csv(csv_file, target="invalid_target")

    # Test drop column missing
    with pytest.raises(DataError, match="columns to drop not found"):
        load_csv(csv_file, drop=["missing_col"])

    # Test non-numeric column
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("f1,f2\n1.0,abc\n", encoding="utf-8")
    with pytest.raises(DataError, match="non-numeric feature columns"):
        load_csv(bad_csv)

    # Test non-finite value in CSV
    nan_csv = tmp_path / "nan.csv"
    nan_csv.write_text("f1,f2\n1.0,NaN\n", encoding="utf-8")
    with pytest.raises(DataError, match="non-finite values"):
        load_csv(nan_csv)


def test_from_arrays_validation():
    from research_workbench.data.loaders import from_arrays

    # Test 1D X array failure
    with pytest.raises(DataError, match="2-dimensional array"):
        from_arrays([1.0, 2.0])

    # Test mismatched length of y
    with pytest.raises(DataError, match="length of y"):
        from_arrays([[1.0, 2.0], [3.0, 4.0]], y=[0])

    # Valid array creation
    ds = from_arrays([[1.0, 2.0], [3.0, 4.0]], y=[0, 1])
    assert ds.X.shape == (2, 2)
    assert len(ds.y) == 2

