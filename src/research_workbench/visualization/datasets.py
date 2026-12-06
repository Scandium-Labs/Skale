"""Dataset visualisation."""

from __future__ import annotations

import numpy as np

__all__ = ["plot_dataset", "plot_pca_projection"]


def _pyplot():
    from ._deps import require_matplotlib

    return require_matplotlib()


def plot_dataset(dataset, ax=None, max_points: int = 2000):
    """Scatter a 2-D dataset, coloured by class when labels are discrete."""

    from ..data.dataset import Dataset

    if not isinstance(dataset, Dataset):
        raise TypeError("plot_dataset expects a research_workbench Dataset")
    plt = _pyplot()
    X = dataset.X
    if X.shape[1] < 2:
        raise ValueError("plot_dataset needs at least two features")
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure
    if X.shape[0] > max_points:
        rng = np.random.default_rng(0)
        indices = rng.choice(X.shape[0], max_points, replace=False)
        X_plot = X[indices]
        y_plot = None if dataset.y is None else dataset.y[indices]
    else:
        X_plot, y_plot = X, dataset.y

    if y_plot is not None and np.asarray(y_plot).ndim == 1 and np.unique(y_plot).size <= 12:
        scatter = ax.scatter(
            X_plot[:, 0], X_plot[:, 1], c=y_plot, cmap="tab10", edgecolor="k", s=26
        )
        fig.colorbar(scatter, ax=ax, label=dataset.target_name)
    elif y_plot is not None and np.asarray(y_plot).ndim == 1:
        scatter = ax.scatter(
            X_plot[:, 0], X_plot[:, 1], c=y_plot, cmap="viridis", edgecolor="k", s=26
        )
        fig.colorbar(scatter, ax=ax, label=dataset.target_name)
    else:
        ax.scatter(X_plot[:, 0], X_plot[:, 1], edgecolor="k", s=26)
    ax.set_xlabel(dataset.feature_names[0])
    ax.set_ylabel(dataset.feature_names[1])
    ax.set_title(dataset.name)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_pca_projection(model, X: np.ndarray, y: np.ndarray | None = None, ax=None):
    """Project data with a fitted PCA model and colour by label."""

    plt = _pyplot()
    scores = model.transform(X)
    if scores.shape[1] < 2:
        raise ValueError("PCA must retain at least two components")
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure
    if y is not None:
        scatter = ax.scatter(
            scores[:, 0], scores[:, 1], c=np.asarray(y), cmap="tab10", edgecolor="k", s=26
        )
        fig.colorbar(scatter, ax=ax)
    else:
        ax.scatter(scores[:, 0], scores[:, 1], edgecolor="k", s=26)
    explained = getattr(model, "explained_variance_ratio_", None)
    if explained is not None and explained.size >= 2:
        ax.set_xlabel(f"PC1 ({explained[0]:.1%} variance)")
        ax.set_ylabel(f"PC2 ({explained[1]:.1%} variance)")
    else:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    ax.set_title("PCA projection")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig
