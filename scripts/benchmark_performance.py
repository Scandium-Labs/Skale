"""Performance smoke script (not a benchmark leaderboard).

Run:

    python scripts/benchmark_performance.py

Reported numbers are machine-dependent and not CI thresholds.
"""

from __future__ import annotations

import platform
import sys
import time

import numpy as np

from research_workbench.data import make_blobs
from research_workbench.models import DecisionTreeClassifier, KMeans
from research_workbench.neural_networks import (
    RNN,
    Conv2D,
    Dense,
    MultiHeadAttention,
    Tensor,
)


def timed(label: str, function) -> None:
    started = time.perf_counter()
    result = function()
    elapsed = time.perf_counter() - started
    print(f"{label:<38}{elapsed * 1000:>10.2f} ms")
    return result


def slow_best_split(tree, X, y):
    """Reference O(n²·k) split scan used only for benchmark comparison."""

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
            weighted = position / n * tree._impurity(left) + (n - position) / n * tree._impurity(
                right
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


def main() -> None:
    rng = np.random.default_rng(0)
    print(f"python {sys.version.split()[0]} | {platform.platform()} | numpy {np.__version__}")

    dataset = make_blobs(n_samples=2000, n_features=10, centers=5, seed=0)
    model = KMeans(n_clusters=5, n_init=3, seed=0)
    timed("KMeans fit 2000x10, k=5", lambda: model.fit(dataset.X))
    print(f"{'  inertia':<38}{model.inertia_:>10.2f}")

    x = Tensor(rng.normal(size=(256, 64)))
    dense = Dense(64, 128, seed=0)
    timed("Dense forward 256x64 -> 128", lambda: dense(x))

    def dense_step():
        dense.zero_grad()
        output = dense(Tensor(rng.normal(size=(256, 64))))
        (output * output).mean().backward()
        return output

    timed("Dense forward + backward", dense_step)

    images = Tensor(rng.normal(size=(2, 1, 16, 16)))
    conv = Conv2D(1, 4, kernel_size=3, padding=1, seed=0)
    timed("Conv2D 2x1x16x16 -> 4 channels", lambda: conv(images))

    def conv_step():
        conv.zero_grad()
        output = conv(images)
        (output * output).sum().backward()
        return output

    timed("Conv2D forward + backward", conv_step)

    tree_data = make_blobs(n_samples=600, n_features=8, centers=3, seed=0)
    tree = DecisionTreeClassifier(max_depth=5, seed=0).fit(tree_data.X, tree_data.y)
    timed(
        "DecisionTree fit 600x8, depth=5",
        lambda: DecisionTreeClassifier(max_depth=5, seed=0).fit(tree_data.X, tree_data.y),
    )
    tree.classes_ = np.unique(tree_data.y)
    tree.n_features_ = tree_data.X.shape[1]
    slow = timed(
        "  slow reference split scan", lambda: slow_best_split(tree, tree_data.X, tree_data.y)
    )
    fast = timed("  optimised split scan", lambda: tree._best_split(tree_data.X, tree_data.y))
    print(f"{'  split match':<38}{str(fast[:2] == slow[:2]):>10}")

    sequence = Tensor(rng.normal(size=(8, 20, 16)))
    attention = MultiHeadAttention(16, 4, seed=0)
    timed("Attention 8x20x16, 4 heads", lambda: attention(sequence))

    rnn = RNN(16, 32, cell="gru", seed=0)
    timed("GRU 8x20x16 forward", lambda: rnn(sequence))


if __name__ == "__main__":
    main()
