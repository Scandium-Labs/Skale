"""Stable 1.x signatures are part of the public contract."""

from __future__ import annotations

import inspect

from research_workbench.assistant import ResearchAssistant, build_experiment_context
from research_workbench.benchmarking import Benchmark
from research_workbench.diagnostics import ModelDiagnostics
from research_workbench.evaluation import ClassificationEvaluator, cross_validate
from research_workbench.experiments import Experiment, grid_search
from research_workbench.reporting import render_model_card
from research_workbench.training import Trainer

EXPECTED = {
    Trainer.__init__: [
        "self",
        "model",
        "optimizer",
        "loss",
        "metrics",
        "callbacks",
        "grad_clip",
        "seed",
        "event_stream",
        "recording_policy",
        "run_id",
    ],
    Trainer.fit: [
        "self",
        "X",
        "y",
        "validation_data",
        "epochs",
        "batch_size",
        "shuffle",
        "verbose",
    ],
    ModelDiagnostics.analyze: [
        "self",
        "history",
        "train_loss",
        "val_loss",
        "y_true",
        "y_pred",
        "y_prob",
        "train_X",
        "test_X",
        "activations",
        "config",
    ],
    Experiment.create: ["name", "config", "seed", "kwargs"],
    ClassificationEvaluator.evaluate: [
        "self",
        "y_true",
        "y_score",
        "y_pred",
        "split",
        "metadata",
    ],
    cross_validate: ["model_factory", "X", "y", "metrics", "n_splits", "seed"],
    grid_search: [
        "model_factory",
        "X",
        "y",
        "param_grid",
        "metrics",
        "n_splits",
        "seed",
        "metric_name",
    ],
    Benchmark.__init__: [
        "self",
        "dataset",
        "models",
        "metrics",
        "repetitions",
        "test_size",
        "seed",
        "warmup",
        "measure_memory",
        "verbose",
        "task",
        "split_strategy",
        "n_splits",
        "on_metric_error",
    ],
    build_experiment_context: ["experiment", "include", "max_chars"],
    ResearchAssistant.build_context: ["self", "experiment", "registry", "include", "max_chars"],
    render_model_card: [
        "experiment",
        "evaluation",
        "diagnostics",
        "intended_use",
        "limitations",
    ],
}


def test_stable_signatures_do_not_drift():
    for callable_object, expected in EXPECTED.items():
        actual = list(inspect.signature(callable_object).parameters)
        assert actual == expected, f"{callable_object} changed: {actual}"
