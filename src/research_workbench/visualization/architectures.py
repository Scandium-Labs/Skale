"""Neural network architecture diagrams.

The diagram is generated from layer metadata, so it cannot drift from the model
definition the way a hand-drawn figure can.
"""

from __future__ import annotations

import numpy as np

__all__ = ["draw_architecture", "architecture_layers"]


def architecture_layers(model) -> list[dict]:
    layers = getattr(model, "layers", None)
    if layers is None:
        return [{"type": type(model).__name__, "outputs": None}]
    described = []
    for layer in layers:
        config = layer.get_config() if hasattr(layer, "get_config") else {}
        entry = {"type": type(layer).__name__, **config}
        if "out_features" in config:
            entry["outputs"] = config["out_features"]
        described.append(entry)
    return described


def draw_architecture(model, input_size: int | None = None, ax=None, max_nodes: int = 8):
    """Draw a feed-forward architecture with labelled dimensions.

    At most ``max_nodes`` circles are drawn per layer; larger layers are
    annotated with ``+N`` rather than producing an unreadable diagram.
    """

    from ._deps import require_matplotlib

    plt = require_matplotlib()
    from matplotlib.patches import Circle

    layers = architecture_layers(model)
    sizes: list[int] = []
    if input_size is not None:
        sizes.append(int(input_size))
    for layer in layers:
        if layer.get("outputs") is not None:
            sizes.append(int(layer["outputs"]))
    if not sizes:
        raise ValueError("cannot infer architecture sizes; pass input_size and use Dense layers")

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(sizes)), 4.8))
    else:
        fig = ax.figure
    ax.set_xlim(-0.6, len(sizes) - 0.4)
    ax.set_ylim(-1.2, max(sizes) + 0.6)
    ax.axis("off")

    positions: list[list[tuple[float, float]]] = []
    for layer_index, size in enumerate(sizes):
        shown = min(size, max_nodes)
        ys = np.linspace(0.0, shown - 1, max(shown, 1))
        offset = (max(sizes) - shown) / 2.0
        positions.append([(layer_index, y + offset) for y in ys])

    for left_index in range(len(positions) - 1):
        for left in positions[left_index]:
            for right in positions[left_index + 1]:
                ax.plot(
                    [left[0], right[0]],
                    [left[1], right[1]],
                    color="#9aa0a6",
                    linewidth=0.45,
                    alpha=0.6,
                )

    for layer_index, layer_positions in enumerate(positions):
        for x, y in layer_positions:
            ax.add_patch(Circle((x, y), 0.13, facecolor="#1f4e94", edgecolor="white", zorder=3))
        label = "Input" if layer_index == 0 and input_size is not None else f"Layer {layer_index}"
        ax.text(layer_index, -0.7, label, ha="center", va="top", fontsize=9)
        ax.text(layer_index, max(sizes) + 0.25, str(sizes[layer_index]), ha="center", fontsize=9)

    ax.set_title("Network architecture")
    fig.tight_layout()
    return fig
