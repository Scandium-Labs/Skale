"""Interactive 3-D surfaces, contours and optimisation paths (Plotly)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = [
    "plot_surface_3d",
    "plot_contour_2d",
    "plot_loss_surface",
    "plot_surface_matplotlib",
]


def _go():
    from ._deps import require_plotly

    return require_plotly()


def _grid(function: Callable, x_range, y_range, resolution: int):
    x = np.linspace(x_range[0], x_range[1], resolution)
    y = np.linspace(y_range[0], y_range[1], resolution)
    xx, yy = np.meshgrid(x, y)
    zz = np.array(
        [function(float(a), float(b)) for a, b in zip(xx.ravel(), yy.ravel(), strict=True)]
    )
    return xx, yy, zz.reshape(xx.shape)


def plot_surface_3d(
    function: Callable[[float, float], float],
    x_range: tuple[float, float] = (-3.0, 3.0),
    y_range: tuple[float, float] | None = None,
    resolution: int = 80,
    colorscale: str = "Viridis",
    show_contour: bool = True,
):
    """Return a Plotly 3-D surface figure for ``z = f(x, y)``."""

    y_range = y_range or x_range
    go = _go()
    xx, yy, zz = _grid(function, x_range, y_range, resolution)
    figure = go.Figure(data=[go.Surface(x=xx, y=yy, z=zz, colorscale=colorscale, name="surface")])
    if show_contour:
        figure.update_traces(
            contours_z=dict(show=True, usecolormap=True, highlightcolor="limegreen")
        )
    figure.update_layout(
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="f(x, y)"),
        title="3-D surface",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return figure


def plot_contour_2d(
    function: Callable[[float, float], float],
    x_range: tuple[float, float] = (-3.0, 3.0),
    y_range: tuple[float, float] | None = None,
    resolution: int = 120,
    path: np.ndarray | None = None,
):
    """Contour plot with an optional optimiser trajectory."""

    y_range = y_range or x_range
    go = _go()
    xx, yy, zz = _grid(function, x_range, y_range, resolution)
    figure = go.Figure(
        data=[
            go.Contour(
                x=xx[0], y=yy[:, 0], z=zz, colorscale="Viridis", contours=dict(showlabels=True)
            )
        ]
    )
    if path is not None:
        path = np.asarray(path)
        figure.add_trace(
            go.Scatter(
                x=path[:, 0],
                y=path[:, 1],
                mode="lines+markers",
                line=dict(color="crimson", width=2),
                marker=dict(size=4),
                name="optimiser path",
            )
        )
    figure.update_layout(xaxis_title="x", yaxis_title="y", title="Contour plot")
    return figure


def plot_loss_surface(
    objective,
    path: np.ndarray | None = None,
    resolution: int = 80,
    kind: str = "surface",
):
    """Plot a named test objective with an optional optimisation path."""

    from ..math_engine.optimisation import get_objective

    obj = get_objective(objective)

    def scalar_objective(a, b):
        return obj.value(np.array([a, b]))

    if kind == "contour":
        return plot_contour_2d(scalar_objective, obj.domain, obj.domain, resolution, path)

    go = _go()
    xx, yy, zz = _grid(scalar_objective, obj.domain, obj.domain, resolution)
    figure = go.Figure(data=[go.Surface(x=xx, y=yy, z=zz, colorscale="Viridis", opacity=0.9)])
    if path is not None:
        path = np.asarray(path)
        z_path = np.array([obj.value(point) for point in path])
        figure.add_trace(
            go.Scatter3d(
                x=path[:, 0],
                y=path[:, 1],
                z=z_path,
                mode="lines+markers",
                line=dict(color="crimson", width=4),
                marker=dict(size=3),
                name="optimiser path",
            )
        )
    figure.update_layout(
        title=f"{obj.name} loss surface",
        scene=dict(xaxis_title="θ₁", yaxis_title="θ₂", zaxis_title="loss"),
    )
    return figure


def plot_surface_matplotlib(
    function: Callable[[float, float], float],
    x_range: tuple[float, float] = (-3.0, 3.0),
    y_range: tuple[float, float] | None = None,
    resolution: int = 60,
):
    """Static Matplotlib surface (useful for reports and tests)."""

    from ._deps import require_matplotlib

    plt = require_matplotlib()
    y_range = y_range or x_range
    xx, yy, zz = _grid(function, x_range, y_range, resolution)
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(xx, yy, zz, cmap="viridis", linewidth=0, antialiased=True)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("f(x, y)")
    ax.set_title("3-D surface")
    fig.tight_layout()
    return fig
