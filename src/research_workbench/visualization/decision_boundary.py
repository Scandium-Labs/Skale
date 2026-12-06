"""Decision boundaries and regression fits."""

from __future__ import annotations

import numpy as np

__all__ = ["plot_decision_boundary", "plot_regression_fit", "plot_confusion_matrix"]


def _pyplot():
    from ._deps import require_matplotlib

    return require_matplotlib()


def plot_decision_boundary(
    model,
    X: np.ndarray,
    y: np.ndarray | None = None,
    resolution: int = 200,
    ax=None,
    title: str = "Decision boundary",
):
    """Render the prediction regions of a two-feature classifier.

    Probabilities are shown when the model exposes ``predict_proba``; otherwise
    the predicted class index is shown.  Works for binary and multiclass models.
    """

    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[1] != 2:
        raise ValueError("decision boundary requires exactly two features")
    plt = _pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 5))
    else:
        fig = ax.figure
    padding = 0.5
    x_min, x_max = X_arr[:, 0].min() - padding, X_arr[:, 0].max() + padding
    y_min, y_max = X_arr[:, 1].min() - padding, X_arr[:, 1].max() + padding
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution), np.linspace(y_min, y_max, resolution)
    )
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(grid))
        if probabilities.ndim == 2 and probabilities.shape[1] == 2:
            field = probabilities[:, 1].reshape(xx.shape)
            contour = ax.contourf(xx, yy, field, levels=20, cmap="RdBu_r", alpha=0.7)
            fig.colorbar(contour, ax=ax, label="P(class = 1)")
        else:
            field = np.argmax(probabilities, axis=1).reshape(xx.shape)
            ax.contourf(xx, yy, field, alpha=0.6, cmap="viridis")
    else:
        field = np.asarray(model.predict(grid)).reshape(xx.shape)
        ax.contourf(xx, yy, field, alpha=0.6, cmap="viridis")

    if y is not None:
        labels = np.asarray(y).ravel()
        scatter = ax.scatter(X_arr[:, 0], X_arr[:, 1], c=labels, cmap="RdBu_r", edgecolor="k", s=28)
        fig.colorbar(scatter, ax=ax, label="class")
    else:
        ax.scatter(X_arr[:, 0], X_arr[:, 1], edgecolor="k", s=28)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_regression_fit(model, X: np.ndarray, y: np.ndarray, ax=None):
    """Scatter targets against predictions with the identity line."""

    plt = _pyplot()
    predictions = np.asarray(model.predict(X), dtype=float).ravel()
    targets = np.asarray(y, dtype=float).ravel()
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 5))
    else:
        fig = ax.figure
    ax.scatter(targets, predictions, alpha=0.6, edgecolor="k", s=26)
    low = min(targets.min(), predictions.min())
    high = max(targets.max(), predictions.max())
    ax.plot([low, high], [low, high], color="tab:red", linestyle="--", label="perfect prediction")
    ax.set_xlabel("actual")
    ax.set_ylabel("predicted")
    ax.set_title("Regression fit")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(matrix: np.ndarray, labels=None, ax=None):
    plt = _pyplot()
    matrix = np.asarray(matrix)
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.figure
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    labels = labels if labels is not None else list(range(matrix.shape[0]))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > matrix.max() / 2 else "black",
            )
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    return fig
