"""tracemalloc peak memory for training with snapshot recording.

Run: python scripts/profile_memory.py
"""

from __future__ import annotations

import tracemalloc

from research_workbench.data import make_xor
from research_workbench.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
from research_workbench.training import RecordingPolicy, Trainer


def main() -> None:
    dataset = make_xor(n_samples=500, seed=0)
    model = Sequential(
        [Dense(2, 32, seed=0), ReLU(), Dense(32, 32, seed=1), ReLU(), Dense(32, 1, seed=2)]
    )
    trainer = Trainer(
        model,
        Adam(model.parameters(), 0.01),
        BCEWithLogitsLoss(),
        recording_policy=RecordingPolicy(activations="every_epoch", max_snapshot_bytes=10_000_000),
        seed=0,
    )
    tracemalloc.start()
    trainer.fit(dataset.X, dataset.y.astype(float), epochs=10, batch_size=32)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"current={current / 1e6:.2f} MB peak={peak / 1e6:.2f} MB")
    print(f"snapshots={len(trainer.snapshots)} bytes={trainer.snapshots.total_bytes}")


if __name__ == "__main__":
    main()
