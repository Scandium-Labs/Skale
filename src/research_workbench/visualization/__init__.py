"""2-D, 3-D and animated visualisation engine.

Matplotlib and Plotly are imported lazily so that importing the library stays
fast and headless-safe.
"""

from .activations import (
    activation_statistics,
    plot_activation_histograms,
    plot_activation_statistics,
    plot_gradient_histograms,
    plot_weight_histograms,
)
from .animations import animate_optimizer, save_animation
from .architectures import architecture_layers, draw_architecture
from .datasets import plot_dataset, plot_pca_projection
from .decision_boundary import plot_confusion_matrix, plot_decision_boundary, plot_regression_fit
from .functions import plot_derivative, plot_function
from .loss_curves import (
    plot_gradient_norms,
    plot_learning_rate,
    plot_loss_curves,
    plot_training_history,
)
from .surfaces_3d import (
    plot_contour_2d,
    plot_loss_surface,
    plot_surface_3d,
    plot_surface_matplotlib,
)

__all__ = [
    "activation_statistics",
    "plot_activation_histograms",
    "plot_activation_statistics",
    "plot_gradient_histograms",
    "plot_weight_histograms",
    "animate_optimizer",
    "save_animation",
    "architecture_layers",
    "draw_architecture",
    "plot_dataset",
    "plot_pca_projection",
    "plot_confusion_matrix",
    "plot_decision_boundary",
    "plot_regression_fit",
    "plot_derivative",
    "plot_function",
    "plot_gradient_norms",
    "plot_learning_rate",
    "plot_loss_curves",
    "plot_training_history",
    "plot_contour_2d",
    "plot_loss_surface",
    "plot_surface_3d",
    "plot_surface_matplotlib",
]
