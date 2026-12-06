"""Deterministic dataset splitting, including stratified and k-fold variants."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..exceptions import DataError
from .dataset import Dataset

__all__ = [
    "Split",
    "train_test_split",
    "stratified_split",
    "KFold",
    "GroupKFold",
    "GroupShuffleSplit",
    "TimeSeriesSplit",
]


@dataclass(slots=True)
class Split:
    train: Dataset
    test: Dataset
    validation: Dataset | None = None

    def __iter__(self):
        if self.validation is None:
            yield self.train
            yield self.test
        else:
            yield self.train
            yield self.validation
            yield self.test


def _indices(n: int, seed: int | None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.permutation(n)


def train_test_split(
    dataset: Dataset,
    test_size: float = 0.2,
    seed: int | None = None,
    shuffle: bool = True,
) -> tuple[Dataset, Dataset]:
    """Split into train/test.  ``test_size`` is a fraction in ``(0, 1)``."""

    if not 0.0 < test_size < 1.0:
        raise DataError("test_size must be in (0, 1)")
    n = dataset.n_samples
    n_test = int(round(n * test_size))
    if n_test < 1 or n_test >= n:
        raise DataError(f"test_size={test_size} leaves an empty split for n={n}")
    indices = _indices(n, seed) if shuffle else np.arange(n)
    test_idx, train_idx = indices[:n_test], indices[n_test:]
    return (
        dataset.subset(train_idx, "train"),
        dataset.subset(test_idx, "test"),
    )


def stratified_split(
    dataset: Dataset,
    test_size: float = 0.2,
    seed: int | None = None,
) -> tuple[Dataset, Dataset]:
    """Class-preserving split for classification targets.

    Falls back to a random split when the target is not 1-D.
    """

    if dataset.y is None or dataset.y.ndim != 1:
        return train_test_split(dataset, test_size, seed)
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []
    for label in np.unique(dataset.y):
        label_indices = np.flatnonzero(dataset.y == label)
        rng.shuffle(label_indices)
        n_test = int(round(label_indices.size * test_size))
        if label_indices.size > 2:
            n_test = min(max(n_test, 1), label_indices.size - 1)
        test_indices.extend(label_indices[:n_test].tolist())
        train_indices.extend(label_indices[n_test:].tolist())
    return (
        dataset.subset(np.array(sorted(train_indices)), "train"),
        dataset.subset(np.array(sorted(test_indices)), "test"),
    )


class KFold:
    """Contiguous-shuffle k-fold cross-validation iterator.

    The permutation is created once with the given seed, so folds are
    reproducible and non-overlapping.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = True, seed: int | None = None) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.seed = seed

    def split(self, dataset: Dataset):
        n = dataset.n_samples
        if self.n_splits > n:
            raise ValueError("n_splits cannot exceed the number of samples")
        indices = _indices(n, self.seed) if self.shuffle else np.arange(n)
        folds = np.array_split(indices, self.n_splits)
        for fold_index, test_idx in enumerate(folds):
            train_idx = np.setdiff1d(indices, test_idx, assume_unique=True)
            yield (
                dataset.subset(train_idx, f"train[fold {fold_index}]"),
                dataset.subset(test_idx, f"test[fold {fold_index}]"),
            )

    def __len__(self) -> int:
        return self.n_splits


class GroupKFold:
    """K-fold where all rows sharing a group stay in one fold.

    ``split`` yields ``(train_indices, test_indices)`` arrays.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = True, seed: int | None = None) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.seed = seed

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("groups are required for GroupKFold")
        groups_arr = np.asarray(groups)
        if groups_arr.ndim != 1 or groups_arr.size != len(X):
            raise ValueError("groups must be 1-D and match the number of samples")
        unique = np.unique(groups_arr)
        if unique.size < self.n_splits:
            raise ValueError(f"n_splits={self.n_splits} exceeds the number of groups={unique.size}")
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(unique.size) if self.shuffle else np.arange(unique.size)
        folds = np.array_split(order, self.n_splits)
        for fold_groups in folds:
            selected = np.isin(groups_arr, unique[fold_groups])
            test_idx = np.flatnonzero(selected)
            train_idx = np.flatnonzero(~selected)
            yield train_idx, test_idx

    def __len__(self) -> int:
        return self.n_splits


class GroupShuffleSplit:
    """Single grouped train/test split; no group crosses the boundary."""

    def __init__(self, test_size: float = 0.2, seed: int | None = None) -> None:
        if not 0.0 < test_size < 1.0:
            raise ValueError("test_size must be in (0, 1)")
        self.test_size = float(test_size)
        self.seed = seed

    def split(self, X, y=None, groups=None) -> tuple[np.ndarray, np.ndarray]:
        if groups is None:
            raise ValueError("groups are required for GroupShuffleSplit")
        groups_arr = np.asarray(groups)
        if groups_arr.ndim != 1 or groups_arr.size != len(X):
            raise ValueError("groups must be 1-D and match the number of samples")
        unique = np.unique(groups_arr)
        n_test = max(1, int(round(unique.size * self.test_size)))
        if n_test >= unique.size:
            raise ValueError("test_size leaves no groups for training")
        rng = np.random.default_rng(self.seed)
        chosen = unique[rng.permutation(unique.size)[:n_test]]
        test_mask = np.isin(groups_arr, chosen)
        return np.flatnonzero(~test_mask), np.flatnonzero(test_mask)


class TimeSeriesSplit:
    """Expanding-window chronological split with an optional gap.

    If ``timestamps`` are supplied, rows are ordered by timestamp (stable for
    duplicates).  The gap is a number of rows between train and test.
    """

    def __init__(self, n_splits: int = 5, test_size: int | None = None, gap: int = 0) -> None:
        if n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        if test_size is not None and test_size < 1:
            raise ValueError("test_size must be >= 1 or None")
        if gap < 0:
            raise ValueError("gap must be non-negative")
        self.n_splits = int(n_splits)
        self.test_size = test_size
        self.gap = int(gap)

    def split(self, X, y=None, timestamps=None):
        n_samples = len(X)
        if timestamps is not None:
            stamps = np.asarray(timestamps)
            if stamps.ndim != 1 or stamps.size != n_samples:
                raise ValueError("timestamps must be 1-D and match the number of samples")
            order = np.argsort(stamps, kind="stable")
        else:
            order = np.arange(n_samples)
        test_size = self.test_size or max(1, n_samples // (self.n_splits + 1))
        first_test_start = n_samples - self.n_splits * test_size - self.gap
        if first_test_start <= 0:
            raise ValueError("not enough samples for the requested splits/test_size")
        for fold in range(self.n_splits):
            train_end = first_test_start + fold * test_size
            test_start = train_end + self.gap
            test_end = test_start + test_size
            if test_end > n_samples:
                break
            train_idx = order[:train_end]
            test_idx = order[test_start:test_end]
            yield train_idx, test_idx

    def __len__(self) -> int:
        return self.n_splits
