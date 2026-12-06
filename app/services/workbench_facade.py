"""Stable service API for the Streamlit dashboard.

Pages call these functions.  Every number returned here is produced by the
library engines; the UI only displays it.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from research_workbench.assistant import ResearchAssistant
from research_workbench.assistant.proposals import proposals_from_experiment
from research_workbench.config import set_seed
from research_workbench.data import (
    StandardScaler,
    make_blobs,
    make_moons,
    make_xor,
    stratified_split,
)
from research_workbench.diagnostics import ModelDiagnostics, diagnose
from research_workbench.evaluation import ClassificationEvaluator, accuracy_score
from research_workbench.experiments import (
    Experiment,
    ExperimentRegistry,
    dataset_hash,
    split_manifest,
)
from research_workbench.math_engine import (
    Calculus,
    get_objective,
    gradient_descent,
    stable_sigmoid,
    tangent_line,
)
from research_workbench.neural_networks import (
    Adam,
    BCEWithLogitsLoss,
    Dense,
    ReLU,
    Sequential,
    Tanh,
)
from research_workbench.reporting import build_report
from research_workbench.training import (
    EventStream,
    RecordingPolicy,
    Trainer,
)
from research_workbench.visualization import (
    draw_architecture,
    plot_contour_2d,
    plot_function,
    plot_loss_curves,
    plot_training_history,
)

from .view_models import MathView, OptimisationView, TrainingRunView

REGISTRY_PATH = Path("outputs/ui/experiments.sqlite")
REPORT_DIR = Path("outputs/ui/reports")

MATH_FUNCTIONS: dict[str, tuple[Any, str]] = {
    "x²": (lambda x: x**2, "f(x) = x²"),
    "x³ − 3x": (lambda x: x**3 - 3 * x, "f(x) = x³ − 3x"),
    "sin(x)": (math.sin, "f(x) = sin(x)"),
    "exp(x)": (math.exp, "f(x) = eˣ"),
    "sigmoid": (lambda x: 1 / (1 + math.exp(-x)), "σ(x) = 1 / (1 + e⁻ˣ)"),
    "tanh": (math.tanh, "f(x) = tanh(x)"),
}

DATASETS = {
    "moons": lambda seed: make_moons(n_samples=500, noise=0.2, seed=seed),
    "xor": lambda seed: make_xor(n_samples=500, noise=0.05, seed=seed),
    "blobs": lambda seed: make_blobs(n_samples=500, centers=2, cluster_std=1.0, seed=seed),
}

OPTIMIZERS = ["gd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw"]
OBJECTIVES = ["quadratic", "rosenbrock", "saddle", "beale", "rastrigin"]


# --------------------------------------------------------------------- math
def math_view(
    function_name: str,
    x_min: float,
    x_max: float,
    point: float,
) -> MathView:
    """Plot a whitelisted function with derivative and tangent."""

    if function_name not in MATH_FUNCTIONS:
        raise ValueError(f"unknown function {function_name!r}")
    function, expression = MATH_FUNCTIONS[function_name]
    if x_min >= x_max:
        raise ValueError("x minimum must be smaller than x maximum")
    figure = plot_function(
        function,
        (x_min, x_max),
        derivative=True,
        show_tangent=True,
        point=point,
        title=expression,
    )
    result = Calculus().derivative(function, point)
    slope, _ = tangent_line(function, point)
    return MathView(
        function_name=function_name,
        expression=expression,
        figure=figure,
        derivative_value=result.value,
        tangent_slope=slope,
        point=point,
    )


# -------------------------------------------------------------- optimisation
def optimisation_view(
    objective: str,
    optimizer: str,
    learning_rate: float,
    iterations: int,
    initial_x: float,
    initial_y: float,
    seed: int = 42,
) -> OptimisationView:
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}")
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {optimizer!r}")
    if learning_rate <= 0:
        raise ValueError("learning rate must be positive")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    result = gradient_descent(
        objective,
        initial_point=np.array([initial_x, initial_y], dtype=float),
        learning_rate=learning_rate,
        iterations=iterations,
        method=optimizer,
        seed=seed,
    )
    obj = get_objective(objective)
    figure = plot_contour_2d(
        lambda a, b: obj.value(np.array([a, b])),
        obj.domain,
        obj.domain,
        resolution=120,
        path=result.path,
    )
    stride = max(1, len(result.path) // 200)
    indices = list(range(0, len(result.path), stride))
    if indices[-1] != len(result.path) - 1:
        indices.append(len(result.path) - 1)
    table = [
        {
            "step": float(index),
            "x": float(result.path[index, 0]),
            "y": float(result.path[index, 1]),
            "loss": float(result.losses[index]),
        }
        for index in indices
    ]
    return OptimisationView(
        objective=objective,
        optimizer=optimizer,
        final_loss=result.final_loss,
        final_point=[float(result.path[-1, 0]), float(result.path[-1, 1])],
        converged=result.converged,
        iterations=result.iterations,
        figure=figure,
        table=table,
    )


# ----------------------------------------------------------------- training
def _build_model(
    input_features: int,
    hidden_layers: list[int],
    activation: str,
    seed: int,
) -> Sequential:
    if not hidden_layers:
        raise ValueError("provide at least one hidden layer size")
    if any(size < 1 for size in hidden_layers):
        raise ValueError("hidden layer sizes must be positive")
    activation_class = ReLU if activation == "relu" else Tanh
    layers: list[Any] = []
    previous = input_features
    for index, size in enumerate(hidden_layers):
        layers.append(Dense(previous, int(size), seed=seed + index))
        layers.append(activation_class())
        previous = int(size)
    layers.append(Dense(previous, 1, seed=seed + len(hidden_layers)))
    return Sequential(layers)


def parameter_count(input_features: int, hidden_layers: list[int]) -> int:
    total = 0
    previous = input_features
    for size in hidden_layers:
        total += previous * size + size
        previous = size
    total += previous + 1
    return total


def function_table(
    function_name: str,
    x_min: float,
    x_max: float,
    samples: int = 9,
) -> list[dict[str, float]]:
    if function_name not in MATH_FUNCTIONS:
        raise ValueError(f"unknown function {function_name!r}")
    function, _ = MATH_FUNCTIONS[function_name]
    xs = np.linspace(x_min, x_max, samples)
    return [{"x": float(x), "f(x)": float(function(float(x)))} for x in xs]


def run_training(config: dict[str, Any], save: bool = True) -> TrainingRunView:
    """Run a small MLP experiment and return a typed view.

    Required config keys: ``dataset``, ``hidden_layers``, ``activation``,
    ``learning_rate``, ``epochs``, ``batch_size``, ``seed``.
    """

    dataset_name = config.get("dataset", "moons")
    if dataset_name not in DATASETS:
        raise ValueError(f"unknown dataset {dataset_name!r}")
    hidden_layers = [int(size) for size in config.get("hidden_layers", [16])]
    activation = config.get("activation", "relu")
    if activation not in {"relu", "tanh"}:
        raise ValueError("activation must be 'relu' or 'tanh'")
    learning_rate = float(config.get("learning_rate", 0.01))
    epochs = int(config.get("epochs", 100))
    batch_size = int(config.get("batch_size", 32))
    seed = int(config.get("seed", 42))
    if learning_rate <= 0:
        raise ValueError("learning rate must be positive")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be >= 1")

    set_seed(seed)
    dataset = DATASETS[dataset_name](seed)
    train_plus_val, test = stratified_split(dataset, test_size=0.2, seed=seed)
    train, validation = stratified_split(train_plus_val, test_size=0.25, seed=seed)
    scaler = StandardScaler().fit(train.X)
    train_X = scaler.transform(train.X)
    validation_X = scaler.transform(validation.X)
    test_X = scaler.transform(test.X)

    model = _build_model(train.n_features, hidden_layers, activation, seed)
    assert model is not None
    stream = EventStream()
    policy = RecordingPolicy(activations="every_epoch", max_snapshot_bytes=20_000_000)
    trainer = Trainer(
        model,
        Adam(model.parameters(), learning_rate=learning_rate),
        BCEWithLogitsLoss(),
        metrics={
            "accuracy": lambda y, p: accuracy_score(
                y.ravel(), (stable_sigmoid(p).ravel() >= 0.5).astype(int)
            )
        },
        event_stream=stream,
        recording_policy=policy,
        seed=seed,
    )
    history = trainer.fit(
        train_X,
        train.y.astype(float),
        validation_data=(validation_X, validation.y.astype(float)),
        epochs=epochs,
        batch_size=batch_size,
    )

    probabilities = stable_sigmoid(model.predict(test_X).ravel())
    evaluation = ClassificationEvaluator().evaluate(
        test.y,
        probabilities,
        split="test",
        metadata={"model": "mlp", "seed": seed, "dataset": dataset_name},
    )
    metrics = {
        "test_accuracy": evaluation["accuracy"],
        "test_roc_auc": evaluation["roc_auc"],
        "val_loss": float(history.val_loss[-1]) if history.val_loss else float("nan"),
    }
    validation_probabilities = stable_sigmoid(model.predict(validation_X).ravel())
    analysis = ModelDiagnostics().analyze(
        history,
        y_true=validation.y,
        y_pred=(validation_probabilities >= 0.5).astype(int),
        y_prob=validation_probabilities,
        train_X=train_X,
        test_X=validation_X,
        config={
            "model": "mlp",
            "dataset": dataset_name,
            "hidden_layers": hidden_layers,
            "activation": activation,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
        },
    )

    experiment = Experiment.create(
        name=f"ui_{dataset_name}_{trainer.run_id}",
        config={
            "model": "mlp",
            "dataset": dataset_name,
            "hidden_layers": hidden_layers,
            "activation": activation,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "run_id": trainer.run_id,
        },
        seed=seed,
        description="Experiment launched from the Research Lab dashboard.",
        dataset_name=dataset.name,
        dataset_hash=dataset_hash(dataset.X, dataset.y),
        model_summary=model.summary(input_shape=(None, train.n_features)),
        metrics=metrics,
        history=history.to_dict(),
        diagnostics=analysis.to_dict(),
        split_manifest=split_manifest(
            {
                "train": (train_X, train.y),
                "validation": (validation_X, validation.y),
                "test": (test_X, test.y),
            },
            seed,
        ),
        notes=["Dashboard experiment; synthetic data; not a production benchmark."],
    )
    experiment.record_evaluation(evaluation)

    report_path = REPORT_DIR / f"{experiment.id}.html"
    if save:
        registry = ExperimentRegistry(REGISTRY_PATH)
        registry.log(experiment)
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        build_report(experiment, diagnostics=analysis).save(report_path)

    return TrainingRunView(
        run_id=trainer.run_id,
        status=trainer.status,
        config=dict(experiment.config),
        metrics=metrics,
        model_summary=model.summary(input_shape=(None, train.n_features)),
        history=history,
        model=model,
        analysis=analysis,
        experiment=experiment,
        report_path=report_path,
        n_events=len(stream),
        snapshot_summary=trainer.snapshot_summary(),
    )


def list_experiments(limit: int = 25) -> list[Experiment]:
    if not REGISTRY_PATH.exists():
        return []
    return ExperimentRegistry(REGISTRY_PATH).list(limit=limit)


def compare_experiments(experiment_ids: list[str], metrics: list[str] | None = None):
    if not experiment_ids:
        raise ValueError("select at least one experiment")
    registry = ExperimentRegistry(REGISTRY_PATH)
    return registry.compare(experiment_ids, metrics)


# --------------------------------------------------------------- diagnostics
DIAGNOSTIC_SCENARIOS: dict[str, tuple[list[float], list[float]]] = {
    "overfitting": (
        [1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.15, 0.1],
        [1.05, 0.9, 0.8, 0.85, 1.0, 1.2, 1.4, 1.6],
    ),
    "underfitting": (
        [1.0, 0.999, 1.0, 0.999, 0.998, 0.999, 0.998],
        [1.1, 1.09, 1.1, 1.08, 1.09, 1.08, 1.08],
    ),
    "learning-rate-too-high": (
        [1.0, 0.7, 1.2, 0.8, 1.3, 0.9, 1.4, 1.1],
        [1.1, 0.8, 1.3, 0.9, 1.4, 1.0, 1.5, 1.2],
    ),
    "healthy": (
        [1.0, 0.8, 0.6, 0.5, 0.45, 0.42, 0.40, 0.39],
        [1.1, 0.9, 0.7, 0.58, 0.5, 0.46, 0.44, 0.43],
    ),
}


def diagnose_scenario(name: str):
    if name not in DIAGNOSTIC_SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}")
    train_loss, val_loss = DIAGNOSTIC_SCENARIOS[name]
    analysis = diagnose(train_loss, val_loss)
    figure = plot_loss_curves(train_loss, val_loss, title=f"Scenario: {name}")
    return analysis, figure, train_loss, val_loss


# ----------------------------------------------------------------- assistant
def assistant_explanation(concept: str) -> str:
    return ResearchAssistant(use_provider=False).explain_concept(concept)


def assistant_concepts() -> list[str]:
    return ResearchAssistant(use_provider=False).list_concepts()


def experiment_proposals(experiment):
    return proposals_from_experiment(experiment)


def architecture_figure(model, input_features: int):
    return draw_architecture(model, input_size=input_features)


def training_history_figure(history):
    return plot_training_history(history)
