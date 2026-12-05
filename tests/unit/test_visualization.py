"""Visualisation smoke tests: data correctness and headless rendering."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import make_blobs, make_moons, make_regression
from research_workbench.evaluation import confusion_matrix
from research_workbench.models import PCA, LinearRegression, LogisticRegression
from research_workbench.neural_networks import Dense, ReLU, Sequential
from research_workbench.training import History
from research_workbench.visualization import (
    activation_statistics,
    animate_optimizer,
    architecture_layers,
    draw_architecture,
    plot_activation_histograms,
    plot_activation_statistics,
    plot_confusion_matrix,
    plot_dataset,
    plot_decision_boundary,
    plot_derivative,
    plot_function,
    plot_gradient_norms,
    plot_loss_curves,
    plot_pca_projection,
    plot_regression_fit,
    plot_surface_3d,
    plot_surface_matplotlib,
    plot_training_history,
    plot_weight_histograms,
)


def test_plot_function_with_tangent():
    figure = plot_function(lambda x: x**2, (-3, 3), derivative=True, show_tangent=True, point=2)
    assert figure is not None
    assert len(figure.axes) >= 1


def test_plot_derivative():
    assert plot_derivative(np.sin) is not None


def test_plot_loss_curves_marks_best():
    figure = plot_loss_curves([1.0, 0.8, 0.6, 0.5], [1.1, 0.9, 0.7, 0.65])
    assert figure is not None


def test_plot_training_history_panels():
    history = History(
        epochs=[1, 2, 3],
        train_loss=[1.0, 0.8, 0.6],
        val_loss=[1.1, 0.9, 0.7],
        learning_rate=[0.01, 0.01, 0.01],
        gradient_norm=[1.0, 0.9, 0.8],
        parameter_norm=[2.0, 2.1, 2.2],
        epoch_time=[0.01, 0.01, 0.01],
        metrics={"train_accuracy": [0.5, 0.7, 0.9], "val_accuracy": [0.4, 0.6, 0.8]},
    )
    figure = plot_training_history(history)
    assert len(figure.axes) == 4
    assert plot_gradient_norms(history) is not None


def test_plot_dataset_and_decision_boundary():
    dataset = make_blobs(n_samples=120, centers=2, seed=1)
    assert plot_dataset(dataset) is not None
    model = LogisticRegression(learning_rate=0.5, epochs=200).fit(dataset.X, dataset.y)
    figure = plot_decision_boundary(model, dataset.X, dataset.y, resolution=40)
    assert figure is not None


def test_plot_regression_and_confusion():
    dataset = make_regression(n_samples=80, noise=0.3, seed=0)
    model = LinearRegression().fit(dataset.X, dataset.y)
    assert plot_regression_fit(model, dataset.X, dataset.y) is not None
    matrix = confusion_matrix([0, 1, 1, 0], [0, 1, 0, 0])
    assert plot_confusion_matrix(matrix, labels=[0, 1]) is not None


def test_plot_pca_projection():
    dataset = make_moons(n_samples=120, noise=0.1, seed=0)
    pca = PCA(n_components=2).fit(dataset.X)
    assert plot_pca_projection(pca, dataset.X, dataset.y) is not None


def test_activation_and_weight_plots():
    activations = {
        "layer1": np.random.default_rng(0).normal(size=(100, 4)),
        "layer2": np.random.default_rng(1).normal(size=(100, 4)),
    }
    stats = activation_statistics(activations)
    assert stats["layer1"]["mean"] == pytest.approx(activations["layer1"].mean())
    assert plot_activation_histograms(activations) is not None
    assert plot_activation_statistics(stats) is not None
    model = Sequential([Dense(4, 8, seed=0), ReLU(), Dense(8, 2, seed=1)])
    model(np.zeros((3, 4)))
    assert plot_weight_histograms(model) is not None


def test_surface_plots():
    figure = plot_surface_matplotlib(lambda x, y: x**2 + y**2, (-2, 2), resolution=15)
    assert figure is not None
    plotly_figure = plot_surface_3d(lambda x, y: x**2 + y**2, (-2, 2), resolution=15)
    assert len(plotly_figure.data) == 1


def test_architecture_diagram():
    model = Sequential([Dense(2, 8, seed=0), ReLU(), Dense(8, 1, seed=1)])
    layers = architecture_layers(model)
    assert layers[0]["type"] == "Dense"
    model(np.zeros((4, 2)))
    assert draw_architecture(model, input_size=2) is not None


def test_animation_creation():
    animation = animate_optimizer("quadratic", "gd", learning_rate=0.1, iterations=20, interval=10)
    assert animation is not None
    # Force one frame to exercise the update callback without saving a file.
    animation._func(0)
