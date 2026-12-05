"""Diagnostics laboratory: inject pathologies and watch the engine find them."""

from __future__ import annotations

from research_workbench.diagnostics import ModelDiagnostics, diagnose
from research_workbench.training import History

scenarios = {
    "overfitting": (
        [1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.15, 0.1],
        [1.05, 0.9, 0.8, 0.85, 1.0, 1.2, 1.4, 1.6],
    ),
    "underfitting": (
        [1.0, 0.999, 1.0, 0.999, 0.998, 0.999, 0.998],
        [1.1, 1.09, 1.1, 1.08, 1.09, 1.08, 1.08],
    ),
    "learning-rate-too-high": (
        [1.0, 0.7, 1.2, 0.8, 1.3, 0.9, 1.4, 1.1],
        [1.1, 0.8, 1.3, 0.9, 1.4, 1.0, 1.5, 1.2],
    ),
    "healthy": (
        [1.0, 0.8, 0.6, 0.5, 0.45, 0.42, 0.40, 0.39],
        [1.1, 0.9, 0.7, 0.58, 0.5, 0.46, 0.44, 0.43],
    ),
}

for name, (train, val) in scenarios.items():
    analysis = diagnose(train, val)
    print(f"\n=== {name} ===")
    if not analysis.report.results:
        print("No issues detected.")
    for result in analysis.report.results:
        print(f"- {result.issue} ({result.severity.value}, {result.confidence:.0%})")
        print("  evidence:", result.evidence)

print("\n=== gradient pathology ===")
history = History(
    epochs=list(range(1, 8)),
    train_loss=[1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
    val_loss=[1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
    gradient_norm=[0.1, 0.1, 0.1, 0.1, 8.0, 0.1, 0.1],
    parameter_norm=[1.0] * 7,
    learning_rate=[0.01] * 7,
    epoch_time=[0.01] * 7,
)
analysis = ModelDiagnostics().analyze(history)
print(analysis.show())
