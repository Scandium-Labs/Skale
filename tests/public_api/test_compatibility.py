"""Compatibility tests for public imports, extras and legacy records."""

from __future__ import annotations

import importlib.metadata as metadata

import pytest


def test_legacy_experiment_payload_loads_with_defaults():
    from research_workbench.experiments import Experiment

    legacy = {
        "name": "legacy",
        "config": {"lr": 0.1},
        "seed": 42,
        "description": "",
        "dataset_name": "toy",
        "dataset_hash": "abc",
        "model_summary": "",
        "metrics": {"accuracy": 0.8},
        "history": {},
        "diagnostics": {},
        "environment": {"python": "3.11.0"},
        "code_version": "deadbeef",
        "status": "completed",
        "notes": [],
        "id": "exp_legacy",
        "created_at": "2024-01-01T00:00:00+00:00",
    }
    experiment = Experiment.from_dict(legacy)
    assert experiment.schema_version == 1
    assert experiment.package_version
    assert experiment.split_manifest == {}
    assert experiment.artifacts == []
    assert experiment.evaluations == []
    assert experiment.parent_experiment_id is None
    assert experiment.to_manifest()["experiment_id"] == "exp_legacy"


def test_legacy_event_json_loads_without_schema_version():
    from research_workbench.training import TrainingEvent

    legacy = {
        "event_type": "epoch_completed",
        "run_id": "run_legacy",
        "sequence": 3,
        "timestamp": "2024-01-01T00:00:00+00:00",
        "epoch": 2,
        "step": 10,
        "payload": {"train_loss": 0.5},
    }
    event = TrainingEvent.from_dict(legacy)
    assert event.schema_version == 1
    assert event.payload["train_loss"] == 0.5


def test_compatibility_import_paths():
    from research_workbench.math_engine.optimisation import gradient_descent as canonical
    from research_workbench.math_engine.optimization import gradient_descent as alias
    from research_workbench.models import Sequential
    from research_workbench.neural_networks.parameter import Parameter
    from research_workbench.training.early_stopping import EarlyStopping

    assert alias is canonical
    assert Sequential is not None
    assert Parameter is not None
    assert EarlyStopping is not None


def test_extras_use_the_documented_names():
    package = metadata.metadata("ai-research-workbench")
    extras = set(package.get_all("Provides-Extra") or [])
    assert {"visualization", "dashboard", "reference", "dev", "all"} <= extras
    assert "ui" not in extras
    assert "app" not in extras


def test_removed_extras_fail_clearly():
    """Installing an old extra name should not be silently equivalent."""

    package = metadata.metadata("ai-research-workbench")
    extras = set(package.get_all("Provides-Extra") or [])
    for removed in ("ui", "app"):
        assert removed not in extras


@pytest.mark.parametrize(
    "legacy_import",
    [
        "from research_workbench.models import Sequential",
        "from research_workbench.neural_networks.parameter import Parameter",
        "from research_workbench.training.early_stopping import EarlyStopping",
    ],
)
def test_legacy_imports_are_executable(legacy_import):
    exec(legacy_import, {})  # noqa: S102 - fixed import strings from the test
