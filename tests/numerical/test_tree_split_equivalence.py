"""Optimised tree split search matches a slow reference."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.models import DecisionTreeClassifier


def brute_best(tree, X, y):
    n = len(y)
    parent = tree._impurity(y)
    best = None
    best_gain = 0.0
    for feature in range(X.shape[1]):
        values = X[:, feature]
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        sorted_labels = y[order]
        for position in range(1, n):
            if sorted_values[position] == sorted_values[position - 1]:
                continue
            if position < tree.min_samples_leaf or n - position < tree.min_samples_leaf:
                continue
            left = sorted_labels[:position]
            right = sorted_labels[position:]
            weighted = (
                position / n * tree._impurity(left)
                + (n - position) / n * tree._impurity(right)
            )
            gain = parent - weighted
            if gain > best_gain + 1e-12:
                best_gain = gain
                best = (
                    feature,
                    0.5 * (sorted_values[position - 1] + sorted_values[position]),
                    float(gain),
                )
    return best


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_optimised_split_matches_bruteforce(criterion):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    y = rng.integers(0, 3, size=120)
    tree = DecisionTreeClassifier(criterion=criterion, min_samples_leaf=2, seed=0)
    tree.classes_ = np.unique(y)
    tree.n_features_ = X.shape[1]
    fast = tree._best_split(X, y)
    slow = brute_best(tree, X, y)
    assert fast is not None and slow is not None
    assert fast[0] == slow[0]
    assert fast[1] == pytest.approx(slow[1])
    assert fast[4] == pytest.approx(slow[2], abs=1e-12)
