"""Read-only assistant context and validated structured explanation."""

from __future__ import annotations

from research_workbench.assistant import ResearchAssistant
from research_workbench.experiments import Experiment

experiment = Experiment.create(
    name="assistant-context-demo",
    config={"model": "mlp", "lr": 0.01, "api_key": "should-be-redacted"},
    seed=7,
    dataset_name="moons",
    dataset_hash="demo-hash",
    model_summary="Model: Sequential\nTotal parameters: 337",
    metrics={"test_accuracy": 0.94, "val_loss": 0.18},
    history={"epochs": [1, 2, 3], "train_loss": [1.0, 0.7, 0.5], "val_loss": [1.1, 0.8, 0.6]},
    diagnostics={
        "report": {
            "results": [
                {
                    "issue": "possible_overfitting",
                    "code": "possible_overfitting",
                    "severity": "high",
                    "confidence": 0.8,
                    "evidence": {"final_train_loss": 0.5, "final_val_loss": 0.6},
                    "limitations": ["A single split can be noisy."],
                    "suggested_experiments": ["add dropout"],
                }
            ]
        },
        "recommendations": [
            {
                "issue": "possible_overfitting",
                "experiment": "add dropout",
                "reason": "validation loss diverges",
                "expected_observation": "smaller gap",
            }
        ],
    },
    split_manifest={"seed": 7, "splits": {"train": {"n_samples": 300}}},
    notes=["synthetic demonstration"],
)

assistant = ResearchAssistant(use_provider=False)

context = assistant.build_context(
    experiment,
    include=("model_summary", "training_history", "evaluation", "diagnostics", "configuration"),
    max_chars=20_000,
)
print(context.to_json())
print("\n--- structured explanation ---")
explanation = assistant.explain_experiment_structured(experiment)
print(explanation.summary)
for observation in explanation.observations:
    print("-", observation.text)
print("limitations:", explanation.limitations)
print("proposals:")
for proposal in explanation.proposed_experiments:
    print(f"  {proposal.experiment} (approval required: {proposal.approval_required})")

print("\nredacted config field:", context["configuration"]["api_key"])
