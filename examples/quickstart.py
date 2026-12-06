"""One complete Python-only workflow.

Run: ``python examples/quickstart.py``

Demonstrates: synthetic data → split → preprocessing → MLP → observable training →
evaluation → diagnostics → experiment record and report.  No Streamlit, no
matplotlib and no network are required.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from research_workbench.config import set_seed
from research_workbench.data import StandardScaler, make_moons, stratified_split
from research_workbench.diagnostics import ModelDiagnostics
from research_workbench.evaluation import ClassificationEvaluator, accuracy_score
from research_workbench.experiments import (
    Experiment,
    ExperimentRegistry,
    dataset_hash,
    split_manifest,
)
from research_workbench.math_engine import stable_sigmoid
from research_workbench.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
from research_workbench.reporting import build_report
from research_workbench.training import EventStream, RecordingPolicy, Trainer

OUTPUT = Path("outputs/quickstart")


def main() -> int:
    seed = 42
    set_seed(seed)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    dataset = make_moons(n_samples=600, noise=0.2, seed=seed)
    train_plus_val, test = stratified_split(dataset, test_size=0.2, seed=seed)
    train, validation = stratified_split(train_plus_val, test_size=0.25, seed=seed)

    scaler = StandardScaler().fit(train.X)
    train_X = scaler.transform(train.X)
    validation_X = scaler.transform(validation.X)
    test_X = scaler.transform(test.X)

    model = Sequential(
        [
            Dense(2, 16, seed=seed),
            ReLU(),
            Dense(16, 16, seed=seed + 1),
            ReLU(),
            Dense(16, 1, seed=seed + 2),
        ]
    )

    events = EventStream()
    policy = RecordingPolicy(activations="every_epoch", max_snapshot_bytes=20_000_000)
    trainer = Trainer(
        model,
        Adam(model.parameters(), learning_rate=0.01),
        BCEWithLogitsLoss(),
        metrics={
            "accuracy": lambda y, p: accuracy_score(
                y.ravel(), (stable_sigmoid(p).ravel() >= 0.5).astype(int)
            )
        },
        event_stream=events,
        recording_policy=policy,
        seed=seed,
    )
    history = trainer.fit(
        train_X,
        train.y.astype(float),
        validation_data=(validation_X, validation.y.astype(float)),
        epochs=80,
        batch_size=32,
    )

    probabilities = stable_sigmoid(model.predict(test_X).ravel())
    evaluation = ClassificationEvaluator().evaluate(
        test.y,
        probabilities,
        split="test",
        metadata={"model": "mlp", "seed": seed, "dataset": dataset.name},
    )
    metrics = {
        "test_accuracy": evaluation["accuracy"],
        "test_roc_auc": evaluation["roc_auc"],
        "val_loss": float(history.val_loss[-1]) if history.val_loss else float("nan"),
    }
    if not np.isfinite(metrics["test_accuracy"]):
        raise RuntimeError("training produced a non-finite accuracy")

    validation_probabilities = stable_sigmoid(model.predict(validation_X).ravel())
    analysis = ModelDiagnostics().analyze(
        history,
        y_true=validation.y,
        y_pred=(validation_probabilities >= 0.5).astype(int),
        y_prob=validation_probabilities,
        train_X=train_X,
        test_X=validation_X,
        config={"model": "mlp", "seed": seed, "epochs": 80},
    )

    experiment = Experiment.create(
        name="quickstart_moons_mlp",
        config={
            "model": "mlp",
            "layers": [2, 16, 16, 1],
            "epochs": 80,
            "batch_size": 32,
            "learning_rate": 0.01,
            "run_id": trainer.run_id,
        },
        seed=seed,
        description="Quickstart: Python-only workflow from data to diagnosed experiment.",
        dataset_name=dataset.name,
        dataset_hash=dataset_hash(dataset.X, dataset.y),
        model_summary=model.summary(input_shape=(None, 2)),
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
        notes=["Synthetic demonstration; metrics do not generalise."],
    )
    experiment.record_evaluation(evaluation)
    registry = ExperimentRegistry(OUTPUT / "experiments.sqlite")
    registry.log(experiment)
    report = build_report(experiment, diagnostics=analysis)
    report_path = report.save(OUTPUT / "report.html")
    report.save(OUTPUT / "report.md")

    print(f"status:          {trainer.status}")
    print(f"events:          {len(events)}")
    print(f"snapshots:       {len(trainer.snapshots)} ({trainer.snapshots.total_bytes} bytes)")
    print(f"test accuracy:   {metrics['test_accuracy']:.4f}")
    print(f"test ROC AUC:    {metrics['test_roc_auc']:.4f}")
    print(f"experiment id:   {experiment.id}")
    print(f"report:          {report_path}")
    print()
    print(analysis.show())

    if trainer.status != "completed":
        raise RuntimeError(f"run did not complete: {trainer.status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
