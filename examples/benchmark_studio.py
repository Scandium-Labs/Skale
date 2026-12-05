"""Benchmark studio: compare learning rates under a controlled protocol."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

from research_workbench.benchmarking import Benchmark
from research_workbench.data import make_moons
from research_workbench.models import LogisticRegression

output = Path("outputs/examples")
output.mkdir(parents=True, exist_ok=True)

dataset = make_moons(n_samples=500, noise=0.2, seed=5)
models = [
    ("lr=0.5", lambda: LogisticRegression(learning_rate=0.5, epochs=400)),
    ("lr=0.1", lambda: LogisticRegression(learning_rate=0.1, epochs=400)),
    ("lr=0.02", lambda: LogisticRegression(learning_rate=0.02, epochs=400)),
]

results = Benchmark(
    dataset=dataset,
    models=models,
    repetitions=3,
    seed=42,
    measure_memory=True,
    verbose=True,
).run()

print()
print(results.compare())
figure = results.plot()
figure.savefig(output / "benchmark.png", dpi=140)
results.report(output / "benchmark.html")
results.report(output / "benchmark.md")
print("reports saved to", output)
