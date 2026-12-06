"""Performance smoke script (not a benchmark leaderboard).

Run:

    python scripts/benchmark_performance.py

Reported numbers are machine-dependent and not CI thresholds.
"""

from __future__ import annotations

import time

import numpy as np

from research_workbench.data import make_blobs
from research_workbench.models import KMeans
from research_workbench.neural_networks import Conv2D, Dense, Tensor


def timed(label: str, function) -> None:
    started = time.perf_counter()
    result = function()
    elapsed = time.perf_counter() - started
    print(f"{label:<38}{elapsed * 1000:>10.2f} ms")
    return result


def main() -> None:
    rng = np.random.default_rng(0)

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


if __name__ == "__main__":
    main()
