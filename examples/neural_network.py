"""A neural network you can inspect: moons, MLP, activations and history."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

from research_workbench.data import StandardScaler, make_moons, stratified_split
from research_workbench.evaluation import accuracy_score, roc_auc_score
from research_workbench.math_engine import stable_sigmoid
from research_workbench.neural_networks import (
    Adam,
    BCEWithLogitsLoss,
    Dense,
    ReLU,
    Sequential,
    Tensor,
    no_grad,
)
from research_workbench.training import EarlyStopping, Trainer
from research_workbench.visualization import (
    activation_statistics,
    draw_architecture,
    plot_activation_statistics,
    plot_training_history,
)

output = Path("outputs/examples")
output.mkdir(parents=True, exist_ok=True)

dataset = make_moons(n_samples=600, noise=0.2, seed=11)
train, test = stratified_split(dataset, test_size=0.25, seed=11)
scaler = StandardScaler().fit(train.X)

model = Sequential(
    [
        Dense(2, 16, seed=1),
        ReLU(),
        Dense(16, 16, seed=2),
        ReLU(),
        Dense(16, 1, seed=3),
    ]
)
print(model.summary(input_shape=(None, 2)))

trainer = Trainer(
    model,
    Adam(model.parameters(), learning_rate=0.01),
    BCEWithLogitsLoss(),
    metrics={
        "accuracy": lambda y, p: accuracy_score(
            y.ravel(), (stable_sigmoid(p).ravel() >= 0.5).astype(int)
        )
    },
    callbacks=[EarlyStopping(patience=25, restore_best=True)],
    seed=11,
)
history = trainer.fit(
    scaler.transform(train.X),
    train.y.astype(float),
    validation_data=(scaler.transform(test.X), test.y.astype(float)),
    epochs=250,
    batch_size=32,
)
print(history.summary())

probabilities = stable_sigmoid(model.predict(scaler.transform(test.X)).ravel())
print("test accuracy:", round(accuracy_score(test.y, (probabilities >= 0.5).astype(int)), 4))
print("test ROC AUC:", round(roc_auc_score(test.y, probabilities), 4))

# Record activations from the first hidden layer for inspection.
first_dense = model.layers[0]
first_activation = model.layers[1]
with no_grad():
    hidden = first_activation(first_dense(Tensor(scaler.transform(train.X))))
stats = activation_statistics({"hidden_1": hidden.data})
print("activation statistics:", {key: round(value, 4) for key, value in stats["hidden_1"].items()})

plot_training_history(history).savefig(output / "mlp_training.png", dpi=140)
plot_activation_statistics(stats).savefig(output / "activation_health.png", dpi=140)
draw_architecture(model, input_size=2).savefig(output / "mlp_architecture.png", dpi=140)
print("figures saved to", output)
