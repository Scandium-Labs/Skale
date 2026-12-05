"""Logistic regression: fit, inspect, evaluate and diagnose."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

from research_workbench.data import make_moons, stratified_split
from research_workbench.diagnostics import ModelDiagnostics
from research_workbench.evaluation import classification_report, confusion_matrix, roc_auc_score
from research_workbench.models import LogisticRegression
from research_workbench.visualization import plot_decision_boundary, plot_loss_curves

output = Path("outputs/examples")
output.mkdir(parents=True, exist_ok=True)

dataset = make_moons(n_samples=500, noise=0.2, seed=7)
train, test = stratified_split(dataset, test_size=0.25, seed=7)

model = LogisticRegression(learning_rate=0.5, epochs=800, l2=1e-4).fit(train.X, train.y)
print(model.equation(["x1", "x2"]))
print()
print(classification_report(test.y, model.predict(test.X)))
print("confusion matrix:\n", confusion_matrix(test.y, model.predict(test.X)))
print("ROC AUC:", round(roc_auc_score(test.y, model.predict_proba(test.X)[:, 1]), 4))

figure = plot_decision_boundary(model, dataset.X, dataset.y, resolution=120)
figure.savefig(output / "logistic_decision_boundary.png", dpi=140)
plot_loss_curves(model.history_.losses).savefig(output / "logistic_loss.png", dpi=140)

analysis = ModelDiagnostics().analyze(
    train_loss=model.history_.losses,
    y_true=test.y,
    y_pred=model.predict(test.X),
)
print()
print(analysis.show())
print()
print("figures:", output)
