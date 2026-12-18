"""CART decision trees and random forests, implemented from scratch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..exceptions import DataError
from .base import BaseModel, ClassifierMixin, RegressorMixin

__all__ = ["DecisionTreeClassifier", "DecisionTreeRegressor", "RandomForestClassifier"]


@dataclass(slots=True)
class _Node:
    feature: int | None = None
    threshold: float | None = None
    left: _Node | None = None
    right: _Node | None = None
    value: Any = None
    proba: np.ndarray = field(default_factory=lambda: np.array([]))
    n_samples: int = 0
    impurity: float = 0.0

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


def _gini(labels: np.ndarray, classes: np.ndarray) -> float:
    if labels.size == 0:
        return 0.0
    probabilities = np.array([np.mean(labels == label) for label in classes])
    return float(1.0 - np.sum(probabilities * probabilities))


def _entropy(labels: np.ndarray, classes: np.ndarray) -> float:
    if labels.size == 0:
        return 0.0
    probabilities = np.array([np.mean(labels == label) for label in classes])
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


class DecisionTreeClassifier(ClassifierMixin, BaseModel):
    """Binary/multiclass CART tree with Gini or entropy impurity."""

    name = "decision_tree"

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        criterion: str = "gini",
        max_features: int | str | None = None,
        seed: int | None = None,
    ) -> None:
        if max_depth is not None and max_depth < 1:
            raise ValueError("max_depth must be >= 1 or None")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1")
        if criterion not in {"gini", "entropy"}:
            raise ValueError("criterion must be 'gini' or 'entropy'")
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.criterion = criterion
        self.max_features = max_features
        self.seed = seed
        self.classes_: np.ndarray | None = None
        self.root_: _Node | None = None
        self.feature_importances_: np.ndarray | None = None
        self.n_features_: int = 0
        self._rng = np.random.default_rng(seed)

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifier:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        y_arr = np.asarray(y).ravel()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different numbers of rows")
        if X_arr.shape[0] == 0:
            raise DataError("cannot fit an empty dataset")
        self.classes_ = np.unique(y_arr)
        self.n_features_ = X_arr.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_)
        self._rng = np.random.default_rng(self.seed)
        self.root_ = self._build(X_arr, y_arr, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ = self.feature_importances_ / total
        return self

    def _impurity(self, labels: np.ndarray) -> float:
        if self.classes_ is None:
            raise DataError("call fit before using this classifier")
        if self.criterion == "gini":
            return _gini(labels, self.classes_)
        return _entropy(labels, self.classes_)

    def _leaf(self, labels: np.ndarray) -> _Node:
        if self.classes_ is None:
            raise DataError("call fit before using this classifier")
        counts = np.array([np.sum(labels == label) for label in self.classes_], dtype=float)
        probabilities = counts / max(counts.sum(), 1.0)
        return _Node(
            value=self.classes_[int(np.argmax(probabilities))],
            proba=probabilities,
            n_samples=int(labels.size),
            impurity=self._impurity(labels),
        )

    def _candidate_features(self) -> np.ndarray:
        features = np.arange(self.n_features_)
        maximum = self.max_features
        if maximum is None:
            return features
        if isinstance(maximum, str):
            if maximum == "sqrt":
                count = max(1, int(np.sqrt(self.n_features_)))
            elif maximum == "log2":
                count = max(1, int(np.log2(self.n_features_)))
            else:
                raise ValueError("max_features string must be 'sqrt' or 'log2'")
            return self._rng.choice(features, size=min(count, self.n_features_), replace=False)
        if isinstance(maximum, int | np.integer):
            return self._rng.choice(
                features, size=min(int(maximum), self.n_features_), replace=False
            )
        raise ValueError("max_features must be None, an int, 'sqrt' or 'log2'")

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int, float, np.ndarray, np.ndarray, float] | None:
        n_samples = X.shape[0]
        if self.classes_ is None:
            raise DataError("call fit before using this classifier")
        parent_impurity = self._impurity(y)
        best: tuple[int, float, np.ndarray, np.ndarray, float] | None = None
        best_gain = 0.0
        total_counts = np.array([np.sum(y == label) for label in self.classes_], dtype=float)
        for feature in self._candidate_features():
            values = X[:, feature]
            order = np.argsort(values, kind="stable")
            sorted_values = values[order]
            sorted_labels = y[order]
            one_hot = (sorted_labels[:, None] == self.classes_[None, :]).astype(float)
            cumulative = np.cumsum(one_hot, axis=0)
            for position in range(1, n_samples):
                if sorted_values[position] == sorted_values[position - 1]:
                    continue
                left_size = position
                right_size = n_samples - position
                if left_size < self.min_samples_leaf or right_size < self.min_samples_leaf:
                    continue
                left_counts = cumulative[position - 1]
                right_counts = total_counts - left_counts
                if self.criterion == "gini":
                    left_p = left_counts / left_size
                    right_p = right_counts / right_size
                    left_impurity = 1.0 - float(np.sum(left_p * left_p))
                    right_impurity = 1.0 - float(np.sum(right_p * right_p))
                else:
                    left_p = left_counts[left_counts > 0] / left_size
                    right_p = right_counts[right_counts > 0] / right_size
                    left_impurity = -float(np.sum(left_p * np.log2(left_p)))
                    right_impurity = -float(np.sum(right_p * np.log2(right_p)))
                weighted = (
                    left_size / n_samples * left_impurity + right_size / n_samples * right_impurity
                )
                gain = parent_impurity - weighted
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    threshold = 0.5 * (sorted_values[position - 1] + sorted_values[position])
                    best = (
                        int(feature),
                        float(threshold),
                        sorted_labels[:position],
                        sorted_labels[position:],
                        float(gain),
                    )
        return best

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        if self.classes_ is None:
            raise DataError("call fit before using this classifier")
        if (
            np.unique(y).size == 1
            or (self.max_depth is not None and depth >= self.max_depth)
            or y.size < self.min_samples_split
        ):
            return self._leaf(y)
        split = self._best_split(X, y)
        if split is None:
            return self._leaf(y)
        feature, threshold, _, _, gain = split
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask
        if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
            return self._leaf(y)
        if self.feature_importances_ is not None:
            self.feature_importances_[feature] += y.size * gain
        return _Node(
            feature=feature,
            threshold=threshold,
            left=self._build(X[left_mask], y[left_mask], depth + 1),
            right=self._build(X[right_mask], y[right_mask], depth + 1),
            n_samples=int(y.size),
            impurity=self._impurity(y),
        )

    def _leaf_for(self, row: np.ndarray) -> _Node:
        if self.root_ is None:
            raise DataError("call fit before predict")
        node = self.root_
        while not node.is_leaf:
            if node.feature is None or node.threshold is None:
                raise DataError("invalid decision tree node")
            node = node.left if row[node.feature] <= node.threshold else node.right  # type: ignore[assignment]
        return node

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise DataError("call fit before predict")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if X_arr.shape[1] != self.n_features_:
            raise DataError(f"expected {self.n_features_} features, got {X_arr.shape[1]}")
        return np.vstack([self._leaf_for(row).proba for row in X_arr])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probabilities = self.predict_proba(X)
        classes = self.classes_
        if classes is None:
            raise DataError("call fit before predict")
        return classes[np.argmax(probabilities, axis=1)]


class RandomForestClassifier(ClassifierMixin, BaseModel):
    """Bagged decision trees with per-split feature subsampling."""

    name = "random_forest"

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | str | None = "sqrt",
        bootstrap: bool = True,
        seed: int | None = None,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1")
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bool(bootstrap)
        self.seed = seed
        self.classes_: np.ndarray | None = None
        self.estimators_: list[DecisionTreeClassifier] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestClassifier:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y).ravel()
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different numbers of rows")
        self.classes_ = np.unique(y_arr)
        if self.classes_.size < 2:
            raise DataError("classification requires at least two classes")
        rng = np.random.default_rng(self.seed)
        importances = np.zeros(X_arr.shape[1])
        self.estimators_ = []
        for _index in range(self.n_estimators):
            tree_seed = int(rng.integers(0, 2**31 - 1))
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                seed=tree_seed,
            )
            indices: np.ndarray
            if self.bootstrap:
                indices = np.asarray(
                    rng.integers(0, X_arr.shape[0], size=X_arr.shape[0]),
                    dtype=np.intp,
                )
            else:
                indices = np.arange(X_arr.shape[0])
            tree.fit(X_arr[indices], y_arr[indices])
            self.estimators_.append(tree)
            if tree.feature_importances_ is not None:
                importances += tree.feature_importances_
        self.feature_importances_ = importances / self.n_estimators
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None or not self.estimators_:
            raise DataError("call fit before predict")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        probabilities = np.zeros((X_arr.shape[0], self.classes_.size))
        for tree in self.estimators_:
            tree_probabilities = tree.predict_proba(X_arr)
            if tree.classes_ is None:
                raise DataError("invalid decision tree in forest")
            for class_index, label in enumerate(tree.classes_):
                forest_index = int(np.flatnonzero(self.classes_ == label)[0])
                probabilities[:, forest_index] += tree_probabilities[:, class_index]
        return probabilities / len(self.estimators_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probabilities = self.predict_proba(X)
        classes = self.classes_
        if classes is None:
            raise DataError("call fit before predict")
        return classes[np.argmax(probabilities, axis=1)]

    @property
    def n_parameters(self) -> int:
        return sum(tree.n_parameters for tree in self.estimators_)


class DecisionTreeRegressor(RegressorMixin, BaseModel):
    """CART regression tree using squared-error reduction."""

    name = "decision_tree_regressor"

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | str | None = None,
        seed: int | None = None,
    ) -> None:
        if max_depth is not None and max_depth < 1:
            raise ValueError("max_depth must be >= 1 or None")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1")
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.seed = seed
        self.root_: _Node | None = None
        self.feature_importances_: np.ndarray | None = None
        self.n_features_: int = 0
        self._rng = np.random.default_rng(seed)

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeRegressor:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        y_arr = np.asarray(y, dtype=float).ravel()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different numbers of rows")
        if X_arr.shape[0] == 0:
            raise DataError("cannot fit an empty dataset")
        self.n_features_ = X_arr.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_)
        self._rng = np.random.default_rng(self.seed)
        self.root_ = self._build(X_arr, y_arr, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ = self.feature_importances_ / total
        return self

    def _candidate_features(self) -> np.ndarray:
        features = np.arange(self.n_features_)
        maximum = self.max_features
        if maximum is None:
            return features
        if isinstance(maximum, str):
            if maximum == "sqrt":
                count = max(1, int(np.sqrt(self.n_features_)))
            elif maximum == "log2":
                count = max(1, int(np.log2(self.n_features_)))
            else:
                raise ValueError("max_features string must be 'sqrt' or 'log2'")
            return self._rng.choice(features, size=min(count, self.n_features_), replace=False)
        if isinstance(maximum, int | np.integer):
            return self._rng.choice(
                features, size=min(int(maximum), self.n_features_), replace=False
            )
        raise ValueError("max_features must be None, an int, 'sqrt' or 'log2'")

    def _leaf(self, y: np.ndarray) -> _Node:
        value = float(np.mean(y))
        return _Node(
            value=value,
            n_samples=int(y.size),
            impurity=float(np.sum((y - value) ** 2)),
        )

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> tuple[int, float, float] | None:
        n_samples = X.shape[0]
        parent_sse = float(np.sum((y - y.mean()) ** 2))
        best: tuple[int, float, float] | None = None
        best_gain = 0.0
        for feature in self._candidate_features():
            values = X[:, feature]
            order = np.argsort(values, kind="stable")
            sorted_values = values[order]
            sorted_y = y[order]
            cumulative = np.cumsum(sorted_y)
            cumulative_squares = np.cumsum(sorted_y * sorted_y)
            total = cumulative[-1]
            total_squares = cumulative_squares[-1]
            for position in range(1, n_samples):
                if sorted_values[position] == sorted_values[position - 1]:
                    continue
                left_size = position
                right_size = n_samples - position
                if left_size < self.min_samples_leaf or right_size < self.min_samples_leaf:
                    continue
                left_sum = cumulative[position - 1]
                left_sq = cumulative_squares[position - 1]
                left_sse = left_sq - left_sum * left_sum / left_size
                right_sum = total - left_sum
                right_sse = (total_squares - left_sq) - right_sum * right_sum / right_size
                gain = parent_sse - (left_sse + right_sse)
                if gain > best_gain + 1e-12:
                    threshold = 0.5 * (sorted_values[position - 1] + sorted_values[position])
                    best = (int(feature), float(threshold), float(gain))
                    best_gain = gain
        return best

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        if (
            y.size < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
            or np.allclose(y, y[0])
        ):
            return self._leaf(y)
        split = self._best_split(X, y)
        if split is None:
            return self._leaf(y)
        feature, threshold, gain = split
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask
        if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
            return self._leaf(y)
        if self.feature_importances_ is not None:
            self.feature_importances_[feature] += y.size * gain
        return _Node(
            feature=feature,
            threshold=threshold,
            left=self._build(X[left_mask], y[left_mask], depth + 1),
            right=self._build(X[right_mask], y[right_mask], depth + 1),
            n_samples=int(y.size),
            impurity=float(np.sum((y - y.mean()) ** 2)),
        )

    def _leaf_for(self, row: np.ndarray) -> _Node:
        if self.root_ is None:
            raise DataError("call fit before predict")
        node = self.root_
        while not node.is_leaf:
            if node.feature is None or node.threshold is None:
                raise DataError("invalid decision tree node")
            node = node.left if row[node.feature] <= node.threshold else node.right  # type: ignore[assignment]
        return node

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if self.root_ is None:
            raise DataError("call fit before predict")
        if X_arr.shape[1] != self.n_features_:
            raise DataError(f"expected {self.n_features_} features, got {X_arr.shape[1]}")
        return np.array([float(self._leaf_for(row).value) for row in X_arr])
