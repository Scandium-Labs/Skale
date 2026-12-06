"""Activation, weight and gradient visualisations."""

from __future__ import annotations

import numpy as np

__all__ = [
    "activation_statistics",
    "plot_activation_histograms",
    "plot_activation_statistics",
    "plot_weight_histograms",
    "plot_gradient_histograms",
]


def _pyplot():
    from ._deps import require_matplotlib

    return require_matplotlib()


def activation_statistics(activations: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Summarise each activation array.

    ``zero_fraction`` exposes dead ReLU units.  ``saturation_fraction`` is only
    defined for bounded activations (sigmoid in ``[0, 1]``, tanh in ``[-1, 1]``);
    for unbounded activations it is reported as ``0.0`` because "near ±1" would
    be meaningless there.
    """

    stats: dict[str, dict[str, float]] = {}
    for name, values in activations.items():
        array = np.asarray(values, dtype=float)
        if array.size == 0:
            continue
        minimum = float(np.min(array))
        maximum = float(np.max(array))
        bounded_sigmoid = minimum >= -0.01 and maximum <= 1.01
        bounded_tanh = minimum >= -1.01 and maximum <= 1.01
        if bounded_sigmoid and minimum >= -0.01:
            saturation = float(np.mean((array < 0.01) | (array > 0.99)))
        elif bounded_tanh:
            saturation = float(np.mean(np.abs(array) > 0.99))
        else:
            saturation = 0.0
        stats[name] = {
            "mean": float(np.mean(array)),
            "std": float(np.std(array)),
            "min": minimum,
            "max": maximum,
            "zero_fraction": float(np.mean(array == 0.0)),
            "saturation_fraction": saturation,
        }
    return stats


def plot_activation_histograms(activations: dict[str, np.ndarray], bins: int = 40):
    plt = _pyplot()
    names = list(activations)
    columns = min(3, max(1, len(names)))
    rows = int(np.ceil(len(names) / columns)) if names else 1
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.0 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, name in zip(axes.ravel(), names, strict=False):
        axis.axis("on")
        values = np.asarray(activations[name], dtype=float).ravel()
        axis.hist(values, bins=bins, color="tab:blue", alpha=0.8)
        axis.set_title(name)
        axis.set_xlabel("activation")
        axis.set_ylabel("count")
        axis.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_activation_statistics(stats: dict[str, dict[str, float]]):
    plt = _pyplot()
    names = list(stats)
    zero = [stats[name]["zero_fraction"] for name in names]
    saturated = [stats[name]["saturation_fraction"] for name in names]
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(names)), 4))
    ax.bar(positions - 0.2, zero, width=0.4, label="zero fraction", color="tab:red")
    ax.bar(positions + 0.2, saturated, width=0.4, label="near-saturation", color="tab:orange")
    ax.set_xticks(positions, names, rotation=30, ha="right")
    ax.set_ylabel("fraction")
    ax.set_ylim(0, 1)
    ax.set_title("Activation health")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_weight_histograms(model, bins: int = 40):
    """Histogram every matrix-valued parameter group."""

    plt = _pyplot()
    groups = [
        (name, parameter.data)
        for name, parameter in model.named_parameters()
        if parameter.data.ndim >= 2
    ]
    if not groups:
        groups = [(name, parameter.data) for name, parameter in model.named_parameters()]
    columns = min(3, max(1, len(groups)))
    rows = int(np.ceil(len(groups) / columns)) if groups else 1
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.0 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, (name, values) in zip(axes.ravel(), groups, strict=False):
        axis.axis("on")
        axis.hist(np.asarray(values).ravel(), bins=bins, color="tab:green", alpha=0.8)
        axis.set_title(name or "parameter")
        axis.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_gradient_histograms(gradients: dict[str, np.ndarray], bins: int = 40):
    plt = _pyplot()
    groups = list(gradients.items())
    columns = min(3, max(1, len(groups)))
    rows = int(np.ceil(len(groups) / columns)) if groups else 1
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.0 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, (name, values) in zip(axes.ravel(), groups, strict=False):
        axis.axis("on")
        axis.hist(np.asarray(values).ravel(), bins=bins, color="tab:purple", alpha=0.8)
        axis.set_title(name)
        axis.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig
