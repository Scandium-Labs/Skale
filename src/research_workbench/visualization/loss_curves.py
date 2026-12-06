"""Loss curves, metric curves and training diagnostics plots."""

from __future__ import annotations

import numpy as np

__all__ = ["plot_loss_curves", "plot_training_history", "plot_learning_rate", "plot_gradient_norms"]


def _pyplot():
    from ._deps import require_matplotlib

    return require_matplotlib()


def plot_loss_curves(
    train_loss,
    val_loss=None,
    ax=None,
    title: str = "Training and validation loss",
    mark_best: bool = True,
):
    plt = _pyplot()
    train = np.asarray(train_loss, dtype=float)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.figure
    epochs = np.arange(1, train.size + 1)
    ax.plot(epochs, train, label="train loss", linewidth=2)
    if val_loss is not None and len(val_loss):
        val = np.asarray(val_loss, dtype=float)
        ax.plot(np.arange(1, val.size + 1), val, label="validation loss", linewidth=2)
        if mark_best and val.size > 1:
            best = int(np.argmin(val))
            ax.scatter(
                [best + 1], [val[best]], color="tab:green", zorder=5, label="best validation"
            )
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_training_history(history, metrics: list[str] | None = None):
    """Plot loss, optional metrics, learning rate and gradient norms.

    Only panels with recorded data are drawn.
    """

    plt = _pyplot()
    panels = 1
    panels += 1 if history.learning_rate else 0
    panels += 1 if history.gradient_norm else 0
    metric_names = metrics or sorted(
        name for name in history.metrics if name.startswith("train_") and name != "train_loss"
    )
    panels += 1 if metric_names else 0
    fig, axes = plt.subplots(panels, 1, figsize=(7.5, 2.6 * panels), sharex=True, squeeze=False)
    axes = axes.ravel()
    epochs = np.asarray(history.epochs, dtype=float)
    plot_loss_curves(history.train_loss, history.val_loss, ax=axes[0])
    index = 1
    if metric_names:
        for name in metric_names:
            axes[index].plot(epochs, history.metrics[name], label=name)
        axes[index].set_ylabel("metric")
        axes[index].legend()
        axes[index].grid(True, alpha=0.3)
        index += 1
    if history.learning_rate:
        axes[index].plot(epochs, history.learning_rate, color="tab:purple")
        axes[index].set_ylabel("learning rate")
        axes[index].set_yscale("log")
        axes[index].grid(True, alpha=0.3)
        index += 1
    if history.gradient_norm:
        axes[index].plot(epochs, history.gradient_norm, color="tab:red")
        axes[index].set_ylabel("gradient norm")
        axes[index].set_yscale("log")
        axes[index].grid(True, alpha=0.3)
        index += 1
    axes[-1].set_xlabel("epoch")
    fig.tight_layout()
    return fig


def plot_learning_rate(history):
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(history.epochs, history.learning_rate)
    ax.set_xlabel("epoch")
    ax.set_ylabel("learning rate")
    ax.set_title("Learning-rate schedule")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_gradient_norms(history):
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(history.epochs, history.gradient_norm, label="gradient norm")
    if history.parameter_norm:
        ax.plot(history.epochs, history.parameter_norm, label="parameter norm")
    ax.set_xlabel("epoch")
    ax.set_ylabel("norm")
    ax.set_yscale("log")
    ax.set_title("Gradient and parameter norms")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
