"""cProfile a small training run.

Run: python scripts/profile_training.py
"""

from __future__ import annotations

import cProfile
import io
import pstats

from research_workbench.data import make_xor
from research_workbench.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
from research_workbench.training import Trainer


def train():
    dataset = make_xor(n_samples=400, seed=0)
    model = Sequential(
        [Dense(2, 32, seed=0), ReLU(), Dense(32, 32, seed=1), ReLU(), Dense(32, 1, seed=2)]
    )
    trainer = Trainer(model, Adam(model.parameters(), 0.01), BCEWithLogitsLoss(), seed=0)
    trainer.fit(dataset.X, dataset.y.astype(float), epochs=20, batch_size=32)


def main() -> None:
    profiler = cProfile.Profile()
    profiler.enable()
    train()
    profiler.disable()
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
    stats.print_stats(15)
    print(stream.getvalue())


if __name__ == "__main__":
    main()
