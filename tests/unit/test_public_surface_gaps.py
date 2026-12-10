"""Top-level public exports without direct coverage elsewhere."""

from __future__ import annotations

import pytest
from skale.exceptions import (
    DiagnosticError,
    ExperimentError,
    NumericalError,
    ShapeError,
    WorkbenchError,
)
from skale.experiments import ExperimentTracker

from skale import WorkbenchConfig


def test_exception_hierarchy_is_consistent():
    for error in (DiagnosticError, NumericalError, ShapeError, ExperimentError):
        assert issubclass(error, WorkbenchError)
    assert isinstance(DiagnosticError("d"), WorkbenchError)
    assert isinstance(NumericalError("n"), ArithmeticError)


def test_workbench_config_defaults_and_directory_creation(tmp_path):
    config = WorkbenchConfig(output_dir=tmp_path / "outputs")
    assert config.output_dir == tmp_path / "outputs"
    assert config.float_precision == "float64"
    assert isinstance(config.seed, int)
    assert not (tmp_path / "outputs").exists()
    config.ensure_dirs()
    assert (tmp_path / "outputs").is_dir()


def test_experiment_tracker_creates_versioned_registry(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.sqlite")
    assert tracker.path.exists()
    assert tracker.schema_version == 1


def test_tracker_rejects_future_schema(tmp_path):
    import sqlite3

    path = tmp_path / "future.sqlite"
    with sqlite3.connect(path) as connection:
        connection.executescript(
            "CREATE TABLE schema_info (version INTEGER NOT NULL);"
            "INSERT INTO schema_info (version) VALUES (99);"
        )
    with pytest.raises(ExperimentError, match="unsupported registry schema"):
        ExperimentTracker(path)
