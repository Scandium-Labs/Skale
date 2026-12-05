"""Assistant demo: offline explanations, experiment summary and proposals."""

from __future__ import annotations

from research_workbench.assistant import ResearchAssistant, format_proposals, propose_experiments
from research_workbench.diagnostics import ModelDiagnostics
from research_workbench.experiments import Experiment

assistant = ResearchAssistant(use_provider=False)

print("=== concept ===")
print(assistant.explain_concept("adam"))

print("\n=== model ===")
from research_workbench.neural_networks import Dense, ReLU, Sequential

model = Sequential([Dense(2, 16, seed=0), ReLU(), Dense(16, 1, seed=1)])
print(assistant.explain_model(model))

print("\n=== experiment ===")
experiment = Experiment.create(
    name="demo-assistant",
    config={"model": "mlp", "epochs": 100},
    metrics={"accuracy": 0.91, "roc_auc": 0.96},
    dataset_name="moons",
    dataset_hash="demo",
)
print(assistant.explain_experiment(experiment))

print("\n=== proposals ===")
analysis = ModelDiagnostics().analyze(
    train_loss=[1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.15, 0.1],
    val_loss=[1.05, 0.9, 0.8, 0.85, 1.0, 1.2, 1.4, 1.6],
)
print(format_proposals(propose_experiments(analysis)))
