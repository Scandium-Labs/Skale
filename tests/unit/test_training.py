"""Unit tests for the trainer, callbacks and checkpoints."""

from __future__ import annotations

import numpy as np
import pytest

from research_workbench.data import make_xor
from research_workbench.evaluation import accuracy_score
from research_workbench.exceptions import ExperimentError
from research_workbench.math_engine import stable_sigmoid
from research_workbench.neural_networks import (
    Adam,
    BatchNorm1d,
    BCEWithLogitsLoss,
    Dense,
    Dropout,
    ReLU,
    Sequential,
    Tensor,
)
from research_workbench.training import (
    Callback,
    EarlyStopping,
    Trainer,
    load_checkpoint,
    save_checkpoint,
)


def build_model(seed: int = 0) -> Sequential:
    return Sequential(
        [
            Dense(2, 16, seed=seed),
            ReLU(),
            Dense(16, 16, seed=seed + 1),
            ReLU(),
            Dense(16, 1, seed=seed + 2),
        ]
    )


def test_trainer_learns_xor_and_records_history():
    dataset = make_xor(n_samples=400, noise=0.05, seed=1)
    model = build_model()
    trainer = Trainer(
        model,
        Adam(model.parameters(), 0.01),
        BCEWithLogitsLoss(),
        metrics={
            "accuracy": lambda y, p: accuracy_score(
                y.ravel(), (stable_sigmoid(p).ravel() >= 0.5).astype(int)
            )
        },
        seed=0,
    )
    history = trainer.fit(
        dataset.X,
        dataset.y.astype(float),
        validation_data=(dataset.X, dataset.y.astype(float)),
        epochs=150,
        batch_size=32,
    )
    assert history.n_epochs == 150
    assert len(history.val_loss) == 150
    assert history.train_loss[-1] < history.train_loss[0]
    assert history.metrics["train_accuracy"][-1] > 0.9
    assert len(history.gradient_norm) == 150
    assert all(np.isfinite(history.gradient_norm))
    assert "History:" in history.summary()


def test_trainer_aligns_single_output_targets():
    """A 1-D target must not broadcast into an (n, n) matrix."""

    X = np.random.default_rng(0).normal(size=(40, 2))
    y = (X[:, 0] > 0).astype(float)
    model = Sequential([Dense(2, 1, seed=0)])
    trainer = Trainer(model, Adam(model.parameters(), 0.01), BCEWithLogitsLoss(), seed=0)
    history = trainer.fit(X, y, epochs=5, batch_size=8)
    assert history.train_loss[-1] < 0.8


def test_evaluate_returns_loss_and_metrics():
    dataset = make_xor(n_samples=100, seed=2)
    model = build_model()
    trainer = Trainer(
        model,
        Adam(model.parameters(), 0.01),
        BCEWithLogitsLoss(),
        metrics={
            "accuracy": lambda y, p: accuracy_score(
                y.ravel(), (stable_sigmoid(p).ravel() >= 0.5).astype(int)
            )
        },
    )
    trainer.fit(dataset.X, dataset.y.astype(float), epochs=3, batch_size=32)
    result = trainer.evaluate(dataset.X, dataset.y.astype(float))
    assert "loss" in result and "accuracy" in result
    assert 0.0 <= result["accuracy"] <= 1.0


def test_callback_receives_epoch_logs():
    dataset = make_xor(n_samples=80, seed=0)
    model = build_model()
    seen: list[int] = []

    class Recorder(Callback):
        def on_epoch_end(self, trainer, logs):
            seen.append(int(logs["epoch"]))

    trainer = Trainer(
        model,
        Adam(model.parameters(), 0.01),
        BCEWithLogitsLoss(),
        callbacks=[Recorder()],
    )
    trainer.fit(dataset.X, dataset.y.astype(float), epochs=4, batch_size=16)
    assert seen == [1, 2, 3, 4]


def test_early_stopping_stops_and_restores_best_weights():
    dataset = make_xor(n_samples=120, seed=0)
    model = build_model()
    stopper = EarlyStopping(monitor="val_loss", patience=2, min_delta=1e9, restore_best=True)
    trainer = Trainer(
        model,
        Adam(model.parameters(), 0.01),
        BCEWithLogitsLoss(),
        callbacks=[stopper],
    )
    history = trainer.fit(
        dataset.X,
        dataset.y.astype(float),
        validation_data=(dataset.X, dataset.y.astype(float)),
        epochs=20,
        batch_size=32,
    )
    assert history.n_epochs < 20
    assert any("early stopping" in warning for warning in history.warnings)
    assert stopper.best_epoch is not None


def test_gradient_clipping_keeps_norms_bounded():
    dataset = make_xor(n_samples=100, seed=0)
    model = build_model()
    trainer = Trainer(
        model,
        Adam(model.parameters(), 0.01),
        BCEWithLogitsLoss(),
        grad_clip=0.5,
    )
    history = trainer.fit(dataset.X, dataset.y.astype(float), epochs=3, batch_size=32)
    assert all(norm <= 0.5 + 1e-6 for norm in history.gradient_norm)


def test_dropout_is_identity_at_eval():
    dropout = Dropout(p=0.5, seed=0)
    x = Tensor(np.ones((10, 4)))
    dropout.train()
    stochastic = dropout(x).data
    assert not np.allclose(stochastic, 1.0)
    dropout.eval()
    deterministic = dropout(x).data
    assert np.allclose(deterministic, 1.0)


def test_batchnorm_updates_running_statistics():
    layer = BatchNorm1d(3)
    layer.train()
    x = Tensor(np.random.default_rng(0).normal(size=(20, 3)) * 3 + 5)
    layer(x)
    assert not np.allclose(layer.running_mean, 0.0)
    layer.eval()
    first = layer(x).data
    second = layer(x).data
    assert np.allclose(first, second)


def test_checkpoint_roundtrip(tmp_path):
    model = build_model()
    optimizer = Adam(model.parameters(), 0.01)
    dataset = make_xor(n_samples=60, seed=0)
    trainer = Trainer(model, optimizer, BCEWithLogitsLoss())
    trainer.fit(dataset.X, dataset.y.astype(float), epochs=2, batch_size=16)

    path = tmp_path / "checkpoint.npz"
    save_checkpoint(path, model, optimizer, metadata={"epoch": 2})
    original = model.predict(dataset.X)

    restored = build_model(seed=99)
    checkpoint = load_checkpoint(path, model=restored)
    assert checkpoint.metadata["epoch"] == 2
    assert np.allclose(restored.predict(dataset.X), original)


def test_loading_missing_checkpoint_raises(tmp_path):
    with pytest.raises(ExperimentError):
        load_checkpoint(tmp_path / "missing.npz")


def test_trainer_status_transitions_completed():
    dataset = make_xor(n_samples=60, seed=0)
    model = build_model()
    trainer = Trainer(model, Adam(model.parameters(), 0.01), BCEWithLogitsLoss(), seed=0)
    assert trainer.status == "idle"
    trainer.fit(dataset.X, dataset.y.astype(float), epochs=2, batch_size=16)
    assert trainer.status == "completed"
    assert trainer.last_error is None


def test_failed_run_records_failure_status():
    class RaisingLoss:
        def __call__(self, prediction, target):
            raise RuntimeError("deliberate loss failure")

    dataset = make_xor(n_samples=40, seed=0)
    model = build_model()
    trainer = Trainer(model, Adam(model.parameters(), 0.01), RaisingLoss(), seed=0)
    with pytest.raises(RuntimeError, match="deliberate loss failure"):
        trainer.fit(dataset.X, dataset.y.astype(float), epochs=2, batch_size=16)
    assert trainer.status == "failed"
    assert isinstance(trainer.last_error, RuntimeError)


def test_early_stopping_marks_run_as_stopped():
    dataset = make_xor(n_samples=80, seed=0)
    model = build_model()
    stopper = EarlyStopping(monitor="val_loss", patience=1, min_delta=1e9)
    trainer = Trainer(
        model,
        Adam(model.parameters(), 0.01),
        BCEWithLogitsLoss(),
        callbacks=[stopper],
    )
    trainer.fit(
        dataset.X,
        dataset.y.astype(float),
        validation_data=(dataset.X, dataset.y.astype(float)),
        epochs=20,
        batch_size=16,
    )
    assert trainer.status == "stopped"


def test_prediction_does_not_mutate_model_state():
    dataset = make_xor(n_samples=50, seed=1)
    model = build_model()
    model.layers.insert(2, Dropout(p=0.3, seed=0))
    trainer = Trainer(model, Adam(model.parameters(), 0.01), BCEWithLogitsLoss(), seed=1)
    trainer.fit(dataset.X, dataset.y.astype(float), epochs=2, batch_size=16)

    before = {name: value.copy() for name, value in model.state_dict().items()}
    first = model.predict(dataset.X)
    second = model.predict(dataset.X)
    after = model.state_dict()

    assert np.allclose(first, second)  # inference mode disables dropout
    for name, value in before.items():
        assert np.array_equal(after[name], value)


def test_changing_optimizer_learning_rate_is_recorded():
    dataset = make_xor(n_samples=40, seed=0)
    model = build_model()
    optimizer = Adam(model.parameters(), 0.01)
    trainer = Trainer(model, optimizer, BCEWithLogitsLoss())
    trainer.fit(dataset.X, dataset.y.astype(float), epochs=2, batch_size=16)
    optimizer.set_learning_rate(0.001)
    history = trainer.fit(dataset.X, dataset.y.astype(float), epochs=2, batch_size=16)
    assert history.learning_rate[-1] == pytest.approx(0.001)
