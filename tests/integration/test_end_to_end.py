"""End-to-end integration test: data → train → evaluate → diagnose → report."""

from __future__ import annotations

from research_workbench.assistant import ResearchAssistant
from research_workbench.data import StandardScaler, make_moons, stratified_split
from research_workbench.diagnostics import ModelDiagnostics
from research_workbench.evaluation import accuracy_score, roc_auc_score
from research_workbench.experiments import Experiment, ExperimentRegistry, dataset_hash
from research_workbench.math_engine import stable_sigmoid
from research_workbench.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
from research_workbench.reporting import build_report
from research_workbench.training import Trainer


def test_complete_workflow(tmp_path):
    seed = 3
    dataset = make_moons(n_samples=300, noise=0.2, seed=seed)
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
    trainer = Trainer(
        model,
        Adam(model.parameters(), 0.01),
        BCEWithLogitsLoss(),
        metrics={
            "accuracy": lambda y, p: accuracy_score(
                y.ravel(), (stable_sigmoid(p).ravel() >= 0.5).astype(int)
            )
        },
        seed=seed,
    )
    history = trainer.fit(
        train_X,
        train.y.astype(float),
        validation_data=(validation_X, validation.y.astype(float)),
        epochs=60,
        batch_size=32,
    )
    assert history.train_loss[-1] < 0.2

    probabilities = stable_sigmoid(model.predict(test_X).ravel())
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(test.y, predictions),
        "roc_auc": roc_auc_score(test.y, probabilities),
    }
    assert metrics["accuracy"] > 0.85
    assert metrics["roc_auc"] > 0.9

    analysis = ModelDiagnostics().analyze(
        history,
        y_true=validation.y,
        y_pred=(stable_sigmoid(model.predict(validation_X).ravel()) >= 0.5).astype(int),
        train_X=train_X,
        test_X=validation_X,
    )
    assert analysis.to_dict()["report"]["results"] is not None

    experiment = Experiment.create(
        name="integration",
        config={"epochs": 60, "batch_size": 32},
        seed=seed,
        dataset_name=dataset.name,
        dataset_hash=dataset_hash(dataset.X, dataset.y),
        model_summary=model.summary(input_shape=(None, 2)),
        metrics=metrics,
        history=history.to_dict(),
        diagnostics=analysis.to_dict(),
    )
    registry = ExperimentRegistry(tmp_path / "experiments.sqlite")
    registry.log(experiment)
    assert registry.get(experiment.id).metrics["accuracy"] == metrics["accuracy"]

    report = build_report(experiment, diagnostics=analysis)
    html = report.save(tmp_path / "report.html")
    markdown = report.save(tmp_path / "report.md")
    payload = report.save(tmp_path / "report.json")
    assert html.exists() and "integration" in html.read_text()
    assert "Experiment report" in markdown.read_text()
    assert '"experiment"' in payload.read_text()

    assistant = ResearchAssistant(use_provider=False)
    explanation = assistant.explain_experiment(experiment)
    assert experiment.id in explanation
    assert "accuracy" in explanation


def test_benchmark_and_assistant_integration():
    from research_workbench.benchmarking import Benchmark
    from research_workbench.data import make_blobs
    from research_workbench.models import LogisticRegression

    dataset = make_blobs(n_samples=160, centers=2, seed=2)
    results = Benchmark(
        dataset=dataset,
        models=[("logistic", lambda: LogisticRegression(learning_rate=0.5, epochs=100))],
        repetitions=1,
        measure_memory=False,
    ).run()
    assert 0.5 <= results.aggregate()["logistic"]["accuracy"]["mean"] <= 1.0
