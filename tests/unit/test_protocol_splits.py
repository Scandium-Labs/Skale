"""Group-aware and time-aware split tests (1.9.0)."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import GroupKFold, GroupShuffleSplit, TimeSeriesSplit


def test_group_kfold_keeps_groups_whole_and_is_reproducible():
    groups = np.repeat(np.arange(10), 4)
    X = np.arange(groups.size)
    first = list(GroupKFold(n_splits=4, seed=3).split(X, groups=groups))
    second = list(GroupKFold(n_splits=4, seed=3).split(X, groups=groups))
    assert len(first) == 4
    for (train1, test1), (train2, test2) in zip(first, second, strict=True):
        assert set(groups[train1]).isdisjoint(groups[test1])
        assert np.array_equal(train1, train2)
        assert np.array_equal(test1, test2)
    seen = np.concatenate([test for _, test in first])
    assert np.array_equal(np.sort(seen), np.arange(groups.size))


def test_group_shuffle_split():
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    train, test = GroupShuffleSplit(test_size=0.25, seed=1).split(np.arange(8), groups=groups)
    assert set(groups[train]).isdisjoint(groups[test])
    assert len(np.unique(groups[test])) == 1


def test_time_series_split_is_chronological_and_respects_gap():
    timestamps = np.arange(20)
    folds = list(
        TimeSeriesSplit(n_splits=3, test_size=3, gap=2).split(np.arange(20), timestamps=timestamps)
    )
    assert len(folds) == 3
    for train, test in folds:
        assert train.max() < test.min()
        assert test.min() - train.max() > 2
        assert np.all(np.diff(timestamps[test]) > 0)


def test_split_validation():
    with pytest.raises(ValueError):
        list(GroupKFold(4).split(np.arange(8), groups=None))
    with pytest.raises(ValueError):
        list(GroupKFold(20).split(np.arange(8), groups=np.arange(8)))
    with pytest.raises(ValueError):
        GroupShuffleSplit(test_size=0.99).split(np.arange(5), groups=np.arange(5))
    with pytest.raises(ValueError):
        list(TimeSeriesSplit(3, test_size=10).split(np.arange(10)))


@pytest.mark.parametrize("n_samples", [20, 50, 100])
@pytest.mark.parametrize("test_size", [0.1, 0.25, 0.4])
def test_train_test_split_property_invariants(n_samples, test_size):
    from research_workbench.data import make_regression, train_test_split

    dataset = make_regression(n_samples=n_samples, seed=42)
    train_a, test_a = train_test_split(dataset, test_size=test_size, seed=123)
    train_b, test_b = train_test_split(dataset, test_size=test_size, seed=123)

    # Invariant 1: Total size equals n_samples
    assert train_a.n_samples + test_a.n_samples == n_samples

    # Invariant 2: Deterministic for fixed seed
    assert np.allclose(train_a.X, train_b.X)
    assert np.allclose(test_a.X, test_b.X)

    # Invariant 3: Expected test size proportion
    expected_test = int(np.round(n_samples * test_size))
    assert test_a.n_samples == expected_test


@pytest.mark.parametrize("n_splits", [2, 4, 5])
@pytest.mark.parametrize("n_samples", [20, 53, 100])
def test_kfold_property_invariants(n_splits, n_samples):
    from research_workbench.data import KFold, make_regression

    dataset = make_regression(n_samples=n_samples, seed=7)
    folds = list(KFold(n_splits=n_splits, seed=7).split(dataset))
    assert len(folds) == n_splits

    all_tests = []
    for train_ds, test_ds in folds:
        # Invariant: train and test sizes sum to total
        assert train_ds.n_samples + test_ds.n_samples == n_samples
        all_tests.append(test_ds.X[:, 0])

    # Invariant: Disjoint union of test sets covers all samples
    flat_test = np.concatenate(all_tests)
    assert len(flat_test) == n_samples
    assert len(np.unique(flat_test)) == n_samples


@pytest.mark.parametrize("n_groups", [5, 8, 12])
@pytest.mark.parametrize("n_splits", [2, 3, 4])
def test_group_kfold_property_invariants(n_groups, n_splits):
    if n_splits > n_groups:
        return
    groups = np.repeat(np.arange(n_groups), 3)
    X = np.arange(groups.size)
    folds = list(GroupKFold(n_splits=n_splits, seed=42).split(X, groups=groups))

    all_test_indices = []
    for train_idx, test_idx in folds:
        # Invariant: Group isolation (no group in train is in test)
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])
        all_test_indices.append(test_idx)

    # Invariant: Union covers all indices
    flat_test = np.concatenate(all_test_indices)
    assert len(flat_test) == groups.size
    assert len(np.unique(flat_test)) == groups.size

