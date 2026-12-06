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
