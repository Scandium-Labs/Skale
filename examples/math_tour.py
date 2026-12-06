"""Mathematical tour: derivatives, gradients and a 3-D surface."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

from research_workbench.math_engine import Calculus, gradient_descent
from research_workbench.visualization import plot_function, plot_surface_matplotlib

output = Path("outputs/examples")
output.mkdir(parents=True, exist_ok=True)

calculus = Calculus()
result = calculus.derivative(lambda x: x**3 - 3 * x, point=2)
print(f"f'(2) = {result.value:.6f} (analytical: 9)")

gradient = calculus.gradient(lambda p: p[0] ** 2 + p[1] ** 2, [1.0, 2.0])
print(f"gradient at (1, 2) = {gradient.gradient}, magnitude = {gradient.magnitude:.4f}")

figure = plot_function(lambda x: x**3 - 3 * x, (-3, 3), derivative=True, show_tangent=True, point=2)
figure.savefig(output / "function_tangent.png", dpi=140)
print("saved", output / "function_tangent.png")

surface = plot_surface_matplotlib(lambda x, y: x**2 - y**2, (-2, 2), resolution=40)
surface.savefig(output / "saddle_surface.png", dpi=140)
print("saved", output / "saddle_surface.png")

for method in ("gd", "momentum", "rmsprop", "adam"):
    run = gradient_descent("rosenbrock", learning_rate=0.01, iterations=500, method=method, seed=42)
    print(
        f"{method:9s} final loss = {run.final_loss:.5f}  iterations = {run.iterations}  converged = {run.converged}"
    )
