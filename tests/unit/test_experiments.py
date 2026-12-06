"""Unit tests for experiments, reproducibility and artifacts."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.exceptions import ExperimentError
from research_workbench.experiments import (
    Experiment,
    ExperimentRegistry,
    ablation_grid,
    artifact_checksum,
    dataset_hash,
    reproducibility_record,
    save_artifact,
    save_json,
)


def make_experiment(name="run", metrics=None, seed=42) -> Experiment:
    return Experiment.create(
        name=name,
        config={"lr": 0.01, "layers": [2, 8, 1]},
        seed=seed,
        dataset_name="toy",
        dataset_hash="abc123",
        metrics=metrics or {"accuracy": 0.9},
    )


def test_experiment_ids_and_environment():
    first = make_experiment()
    second = make_experiment()
    assert first.id.startswith("exp_")
    assert first.id != second.id
    assert first.environment["python"]
    assert first.to_dict()["seed"] == 42
    restored = Experiment.from_dict(first.to_dict())
    assert restored.id == first.id
    assert restored.metrics == first.metrics


def test_tracker_log_get_list_delete(tmp_path):
    tracker = ExperimentRegistry(tmp_path / "experiments.sqlite")
    experiment = make_experiment()
    tracker.log(experiment)
    assert len(tracker) == 1
    fetched = tracker.get(experiment.id)
    assert fetched.name == experiment.name
    assert fetched.metrics == experiment.metrics
    assert tracker.list()[0].id == experiment.id
    assert tracker.delete(experiment.id)
    assert len(tracker) == 0
    with pytest.raises(ExperimentError):
        tracker.get(experiment.id)


def test_registry_compare_and_best(tmp_path):
    registry = ExperimentRegistry(tmp_path / "experiments.sqlite")
    a = make_experiment("a", {"accuracy": 0.8, "f1": 0.7})
    b = make_experiment("b", {"accuracy": 0.9, "f1": 0.8})
    registry.log(a)
    registry.log(b)
    comparison = registry.compare([a.id, b.id], ["accuracy", "f1"])
    assert comparison["aggregate"]["accuracy"]["mean"] == pytest.approx(0.85)
    assert comparison["table"][b.id]["accuracy"] == 0.9
    assert "accuracy" in registry.compare_text([a.id, b.id])
    assert registry.best("accuracy").id == b.id
    assert registry.best("accuracy", mode="min").id == a.id
    assert "a" in registry.summary_table()


def test_ablation_grid_and_run(tmp_path):
    grid = ablation_grid({"dropout": [0.0, 0.2], "weight_decay": [0.0, 0.01]})
    assert len(grid) == 4
    assert {"dropout": 0.2, "weight_decay": 0.01} in grid

    registry = ExperimentRegistry(tmp_path / "experiments.sqlite")

    def runner(name, config):
        experiment = Experiment.create(name=name, config=config)
        experiment.metrics["loss"] = float(config.get("dropout", 0.0))
        return experiment

    experiments = registry.run_ablation({"lr": 0.01}, {"dropout": [0.0, 0.2]}, runner)
    assert len(experiments) == 2
    assert len(registry) == 2


def test_dataset_hash_deterministic_and_sensitive():
    X = np.arange(12.0).reshape(4, 3)
    y = np.array([0, 1, 0, 1])
    assert dataset_hash(X, y) == dataset_hash(X.copy(), y.copy())
    assert dataset_hash(X, y) != dataset_hash(X + 1, y)


def test_reproducibility_record():
    record = reproducibility_record(7, np.zeros((3, 2)), config={"a": 1})
    assert record.seed == 7
    assert record.to_dict()["config_json"] == '{"a": 1}'
    assert record.caveats()


def test_artifacts_have_checksums(tmp_path):
    path = tmp_path / "values.npy"
    artifact = save_artifact(path, np.arange(5))
    assert artifact.checksum == artifact_checksum(artifact.path)
    assert artifact.size_bytes > 0
    json_artifact = save_json(tmp_path / "data.json", {"x": 1})
    assert json_artifact.checksum


def test_seed_control_is_repeatable():
    from research_workbench.experiments import seed_everything

    seed_everything(123)
    first = np.random.rand(3)
    seed_everything(123)
    second = np.random.rand(3)
    assert np.allclose(first, second)


def test_experiment_schema_version_and_backward_compatibility():
    from research_workbench.experiments import Experiment

    experiment = make_experiment()
    assert experiment.schema_version == 1
    payload = experiment.to_dict()
    assert payload["schema_version"] == 1
    legacy = dict(payload)
    legacy.pop("schema_version")
    assert Experiment.from_dict(legacy).schema_version == 1
    with pytest.raises(ValueError):
        Experiment.from_dict({**payload, "schema_version": 99})


def test_experiment_manifest_and_artifact_lifecycle(tmp_path):
    from research_workbench.evaluation import RegressionEvaluator
    from research_workbench.experiments import save_artifact, split_manifest, verify_artifact

    X = np.arange(12.0).reshape(6, 2)
    y = np.array([0, 1, 0, 1, 0, 1])
    manifest = split_manifest({"train": (X[:4], y[:4]), "test": (X[4:], y[4:])}, seed=42)
    assert manifest["splits"]["train"]["n_samples"] == 4
    assert "class_counts" in manifest["splits"]["test"]

    experiment = make_experiment()
    experiment.split_manifest = manifest
    experiment.parent_experiment_id = "exp_parent"
    artifact = save_artifact(tmp_path / "history.npy", np.arange(4))
    experiment.record_artifact(artifact)
    evaluation = RegressionEvaluator().evaluate([1.0, 2.0, 3.0], [1.1, 1.9, 3.2])
    experiment.record_evaluation(evaluation)

    payload = experiment.to_manifest()
    assert payload["experiment_id"] == experiment.id
    assert payload["data"]["split_manifest"]["seed"] == 42
    assert payload["artifacts"][0]["checksum"] == artifact.checksum
    assert payload["evaluation"]["results"][0]["split"] == "test"
    assert payload["code"]["package_version"] == experiment.package_version
    assert verify_artifact(artifact) is True
    (tmp_path / "history.npy").write_bytes(b"corrupted")
    assert verify_artifact(artifact) is False


def test_record_artifact_requires_integrity_fields():
    experiment = make_experiment()
    with pytest.raises(ValueError):
        experiment.record_artifact({"path": "x"})


def test_registry_reports_schema_version_and_rejects_future(tmp_path):
    import sqlite3

    path = tmp_path / "experiments.sqlite"
    registry = ExperimentRegistry(path)
    assert registry.schema_version == 1
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE schema_info SET version = 2")
        connection.commit()
    with pytest.raises(Exception, match="unsupported registry schema"):
        ExperimentRegistry(path)


def test_experiment_rejects_unknown_status():
    from research_workbench.experiments import Experiment

    with pytest.raises(ValueError):
        Experiment(name="x", status="finished")
