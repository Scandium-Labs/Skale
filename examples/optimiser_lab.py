"""Optimiser laboratory: compare trajectories on Rosenbrock and animate Adam."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from research_workbench.math_engine import get_objective, gradient_descent
from research_workbench.visualization import animate_optimizer, save_animation

output = Path("outputs/examples")
output.mkdir(parents=True, exist_ok=True)

objective = get_objective("rosenbrock")
methods = {
    "gd": 0.001,
    "momentum": 0.0005,
    "rmsprop": 0.01,
    "adam": 0.01,
}
fig, ax = plt.subplots(figsize=(8, 5.5))
grid = np.linspace(*objective.domain, 200)
xx, yy = np.meshgrid(grid, grid)
zz = np.array(
    [objective.value(np.array([a, b])) for a, b in zip(xx.ravel(), yy.ravel(), strict=True)]
).reshape(xx.shape)
ax.contourf(xx, yy, zz, levels=np.geomspace(1e-3, zz.max(), 25), cmap="viridis", alpha=0.75)

for method, learning_rate in methods.items():
    run = gradient_descent(
        "rosenbrock", learning_rate=learning_rate, iterations=400, method=method, seed=42
    )
    ax.plot(
        run.path[:, 0],
        run.path[:, 1],
        linewidth=1.5,
        label=f"{method} (final {run.final_loss:.4f})",
    )
    print(f"{method:9s} final loss={run.final_loss:.6f} converged={run.converged}")

ax.set_xlim(objective.domain)
ax.set_ylim(objective.domain)
ax.set_title("Optimiser trajectories on Rosenbrock")
ax.legend()
fig.tight_layout()
fig.savefig(output / "optimizer_paths.png", dpi=140)
print("saved", output / "optimizer_paths.png")

animation = animate_optimizer("rosenbrock", "adam", learning_rate=0.01, iterations=300, trail=40)
save_animation(animation, str(output / "adam_rosenbrock.gif"), fps=20)
print("saved", output / "adam_rosenbrock.gif")
