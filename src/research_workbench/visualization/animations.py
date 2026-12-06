"""Optimiser animations rendered from recorded trajectories.

Frames are produced from a stored path; the model is never re-run per frame.
This keeps animation generation cheap and deterministic.
"""

from __future__ import annotations

import numpy as np

from ..math_engine.optimisation import get_objective, gradient_descent

__all__ = ["animate_optimizer", "save_animation"]


def animate_optimizer(
    function: str = "rosenbrock",
    optimizer: str = "adam",
    learning_rate: float = 0.01,
    iterations: int = 300,
    interval: int = 40,
    trail: int | None = None,
    seed: int | None = 42,
):
    """Animate an optimiser moving across a 2-D loss surface.

    Parameters
    ----------
    function:
        Key in ``OBJECTIVES`` (``quadratic``, ``rosenbrock``, ``saddle``, ...).
    optimizer:
        ``gd``, ``momentum``, ``nesterov``, ``adagrad``, ``rmsprop``, ``adam``.
    trail:
        Number of past steps shown at once; ``None`` shows the full path.

    Returns a Matplotlib ``FuncAnimation``.  Call ``save_animation(anim, path)``
    to export a GIF (requires Pillow).
    """

    from ._deps import require_matplotlib

    plt = require_matplotlib()
    from matplotlib.animation import FuncAnimation

    objective = get_objective(function)
    result = gradient_descent(
        objective,
        learning_rate=learning_rate,
        iterations=iterations,
        method=optimizer,
        seed=seed,
    )
    path, losses = result.path, np.asarray(result.losses)
    resolution = 90
    x = np.linspace(objective.domain[0], objective.domain[1], resolution)
    y = np.linspace(objective.domain[0], objective.domain[1], resolution)
    xx, yy = np.meshgrid(x, y)
    zz = np.array(
        [objective.value(np.array([a, b])) for a, b in zip(xx.ravel(), yy.ravel(), strict=True)]
    ).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    levels = np.geomspace(max(np.min(zz), 1e-6), max(np.max(zz), 1e-3), 25)
    ax.contourf(xx, yy, zz, levels=levels, cmap="viridis", alpha=0.85)
    ax.contour(xx, yy, zz, levels=levels, colors="k", linewidths=0.25, alpha=0.5)
    (point,) = ax.plot([], [], "o", color="crimson", markersize=8)
    (line,) = ax.plot([], [], "-", color="crimson", linewidth=1.5, alpha=0.9)
    label = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", color="white")
    ax.set_xlim(objective.domain)
    ax.set_ylim(objective.domain)
    ax.set_xlabel("θ₁")
    ax.set_ylabel("θ₂")
    ax.set_title(f"{optimizer.upper()} on {objective.name} (lr={learning_rate})")

    step = max(1, len(path) // 240)
    frames = list(range(0, len(path), step))
    if frames[-1] != len(path) - 1:
        frames.append(len(path) - 1)
    window = trail if trail is not None else len(path)

    def update(frame_index: int):
        start = max(0, frame_index - window + 1)
        segment = path[start : frame_index + 1]
        line.set_data(segment[:, 0], segment[:, 1])
        point.set_data([path[frame_index, 0]], [path[frame_index, 1]])
        label.set_text(
            f"step {frame_index}\nloss {losses[frame_index]:.4g}\n"
            f"θ = ({path[frame_index, 0]:.3f}, {path[frame_index, 1]:.3f})"
        )
        return line, point, label

    animation = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False)
    fig.tight_layout()
    return animation


def save_animation(animation, path: str = "optimizer.gif", fps: int = 20) -> str:
    """Export an animation.  GIF requires Pillow; MP4 requires ffmpeg."""

    animation.save(path, fps=fps)
    return path
