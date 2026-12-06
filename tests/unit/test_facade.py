"""Tests for the dashboard facade (no Streamlit needed)."""

from __future__ import annotations

import numpy as np
import pytest

from app.services import workbench_facade as facade


def test_math_view_returns_derivative_and_tangent():
    view = facade.math_view("x²", -3, 3, 1.0)
    assert view.derivative_value == pytest.approx(2.0, rel=1e-4)
    assert view.tangent_slope == pytest.approx(2.0, rel=1e-4)
    assert view.figure is not None


def test_function_table_is_sampled():
    table = facade.function_table("x²", -1, 1, samples=5)
    assert len(table) == 5
    assert table[0]["f(x)"] == pytest.approx(1.0)
    assert table[-1]["f(x)"] == pytest.approx(1.0)


def test_optimisation_view_reduces_loss():
    view = facade.optimisation_view("quadratic", "adam", 0.1, 100, 3.0, -4.0)
    assert view.final_loss < 1.0
    assert len(view.table) > 0
    assert view.figure is not None


def test_training_view_and_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(facade, "REGISTRY_PATH", tmp_path / "experiments.sqlite")
    monkeypatch.setattr(facade, "REPORT_DIR", tmp_path / "reports")

    view = facade.run_training(
        {
            "dataset": "xor",
            "hidden_layers": [8, 8],
            "activation": "relu",
            "learning_rate": 0.02,
            "epochs": 12,
            "batch_size": 32,
            "seed": 1,
        }
    )
    assert view.status == "completed"
    assert 0.0 <= view.metrics["test_accuracy"] <= 1.0
    assert np.isfinite(view.metrics["val_loss"])
    assert view.report_path.exists()
    assert view.n_events > 0
    assert facade.list_experiments()
    comparison = facade.compare_experiments([view.experiment.id], ["test_accuracy"])
    assert comparison["table"][view.experiment.id]["test_accuracy"] == pytest.approx(
        view.metrics["test_accuracy"]
    )


def test_invalid_training_config_raises():
    with pytest.raises(ValueError):
        facade.run_training({"dataset": "nope"})
    with pytest.raises(ValueError):
        facade.run_training({"dataset": "xor", "hidden_layers": [0]})
    with pytest.raises(ValueError):
        facade.run_training({"dataset": "xor", "hidden_layers": [4], "activation": "sigmoid"})


def test_diagnostics_scenarios_are_deterministic():
    first = facade.diagnose_scenario("overfitting")
    second = facade.diagnose_scenario("overfitting")
    assert first[0].to_dict() == second[0].to_dict()
