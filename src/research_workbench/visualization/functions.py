"""2-D function, derivative and tangent visualisation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = ["plot_function", "plot_derivative"]


def _pyplot():
    from ._deps import require_matplotlib

    return require_matplotlib()


def plot_function(
    function: Callable[[float], float],
    x_range: tuple[float, float] = (-5.0, 5.0),
    derivative: bool = False,
    show_tangent: bool = False,
    point: float | None = None,
    samples: int = 400,
    ax=None,
    title: str | None = None,
):
    """Plot ``f(x)`` with optional derivative curve and tangent line.

    Returns a Matplotlib ``Figure``.  The figure is not shown, so the function is
    safe to call in scripts, tests and notebooks alike.
    """

    if x_range[0] >= x_range[1]:
        raise ValueError("x_range must be increasing")
    plt = _pyplot()
    xs = np.linspace(x_range[0], x_range[1], samples)
    ys = np.array([function(float(x)) for x in xs])
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    else:
        fig = ax.figure
    ax.plot(xs, ys, label="f(x)", linewidth=2)

    if derivative:
        h = 1e-6
        slopes = np.array([(function(float(x + h)) - function(float(x - h))) / (2 * h) for x in xs])
        ax.plot(xs, slopes, label="f'(x)", linestyle="--", linewidth=1.5)

    if show_tangent:
        if point is None:
            raise ValueError("show_tangent requires point")
        h = 1e-6
        slope = (function(point + h) - function(point - h)) / (2 * h)
        intercept = function(point) - slope * point
        tangent_x = np.array([point - 1.0, point + 1.0])
        ax.plot(tangent_x, slope * tangent_x + intercept, color="tab:red", label="tangent")
        ax.scatter([point], [function(point)], color="tab:red", zorder=5)
        ax.annotate(
            f"f'({point:g}) = {slope:.4g}",
            xy=(point, function(point)),
            xytext=(10, 20),
            textcoords="offset points",
        )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title or "Function and derivative")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_derivative(
    function: Callable[[float], float],
    x_range: tuple[float, float] = (-5.0, 5.0),
    samples: int = 400,
    ax=None,
):
    """Plot ``f`` and ``f'`` on separate stacked axes."""

    plt = _pyplot()
    xs = np.linspace(x_range[0], x_range[1], samples)
    ys = np.array([function(float(x)) for x in xs])
    h = 1e-6
    slopes = np.array([(function(float(x + h)) - function(float(x - h))) / (2 * h) for x in xs])
    if ax is None:
        fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    else:
        fig = ax.figure
        axes = [ax, ax.twinx()]
    axes[0].plot(xs, ys, linewidth=2)
    axes[0].set_ylabel("f(x)")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(xs, slopes, color="tab:orange")
    axes[1].set_ylabel("f'(x)")
    axes[1].set_xlabel("x")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
