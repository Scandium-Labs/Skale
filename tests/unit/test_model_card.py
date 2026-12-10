"""Model-card and split-manifest comparison tests."""

from __future__ import annotations

from research_workbench.evaluation import RegressionEvaluator
from research_workbench.experiments import Experiment, compare_split_manifests
from research_workbench.reporting import render_model_card, save_model_card


def make_experiment():
    return Experiment.create(
        name="card-demo",
        config={"lr": 0.01},
        seed=7,
        dataset_name="moons",
        dataset_hash="dataset-hash",
        model_summary="Model: Sequential\nTotal parameters: 42",
        metrics={"test_accuracy": 0.91},
        diagnostics={
            "report": {
                "results": [
                    {
                        "code": "possible_overfitting",
                        "severity": "high",
                        "confidence": 0.8,
                        "limitations": ["single split"],
                    }
                ]
            }
        },
        split_manifest={"seed": 7, "splits": {"train": {"dataset_hash": "a", "n_samples": 10}}},
        notes=["synthetic"],
    )


def test_model_card_contains_recorded_evidence(tmp_path):
    experiment = make_experiment()
    evaluation = RegressionEvaluator().evaluate([1, 2, 3], [1.1, 2.1, 2.9], split="test")
    card = render_model_card(experiment, evaluation=evaluation)
    assert "# SKALE model card: card-demo" in card
    assert "test_accuracy" in card
    assert "test_mae" in card
    assert "possible_overfitting" in card
    assert "single split" in card
    assert "Dataset hash" in card
    path = save_model_card(tmp_path / "card.md", experiment)
    assert path.exists()
    assert "SKALE model card" in path.read_text()


def test_model_card_without_optional_evidence():
    card = render_model_card(make_experiment(), diagnostics={}, limitations=["custom limit"])
    assert "No diagnostic findings recorded." in card
    assert "custom limit" in card
    assert "A seed does not guarantee" in card


def test_split_manifest_comparison():
    left = {"seed": 1, "splits": {"train": {"dataset_hash": "a", "n_samples": 10}}}
    right = {"seed": 1, "splits": {"train": {"dataset_hash": "a", "n_samples": 10}}}
    same = compare_split_manifests(left, right)
    assert same["compatible"] is True

    changed = {"seed": 1, "splits": {"train": {"dataset_hash": "b", "n_samples": 10}}}
    difference = compare_split_manifests(left, changed)
    assert difference["compatible"] is False
    assert difference["differences"]["train"]["dataset_hash"]["left"] == "a"


def test_split_comparison_handles_missing_splits():
    left = {"splits": {"train": {"dataset_hash": "a"}}}
    right = {"splits": {"test": {"dataset_hash": "b"}}}
    result = compare_split_manifests(left, right)
    assert result["compatible"] is False
    assert "train" in result["differences"]
    assert "test" in result["differences"]
