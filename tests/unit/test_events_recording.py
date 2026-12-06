"""Event stream, recording policy and snapshot store tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from research_workbench.data import make_xor
from research_workbench.neural_networks import (
    Adam,
    BatchNorm1d,
    BCEWithLogitsLoss,
    Dense,
    ReLU,
    Sequential,
)
from research_workbench.training import (
    EarlyStopping,
    EventStream,
    EventType,
    RecordingPolicy,
    Snapshot,
    SnapshotStore,
    Trainer,
)


def build_model(seed: int = 0) -> Sequential:
    return Sequential([Dense(2, 8, seed=seed), ReLU(), Dense(8, 1, seed=seed + 1)])


def build_trainer(model, **kwargs) -> Trainer:
    return Trainer(
        model,
        Adam(model.parameters(), 0.01),
        BCEWithLogitsLoss(),
        seed=0,
        **kwargs,
    )


def test_event_stream_orders_and_serialises(tmp_path):
    stream = EventStream()
    received = []
    stream.subscribe(received.append)
    first = stream.emit(EventType.RUN_STARTED, "run_1", epochs=2)
    second = stream.emit(EventType.EPOCH_COMPLETED, "run_1", epoch=1, train_loss=0.5)
    assert first.sequence == 1
    assert second.sequence == 2
    assert received == [first, second]

    path = stream.save_jsonl(tmp_path / "events.jsonl")
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["event_type"] == "run_started"

    restored = EventStream.from_jsonl(path)
    assert len(restored) == 2
    assert restored.events[1].epoch == 1
    assert restored.events[1].payload["train_loss"] == 0.5


def test_event_stream_is_bounded():
    stream = EventStream(max_events=3)
    for index in range(5):
        stream.emit(EventType.EPOCH_STARTED, "run", epoch=index)
    assert len(stream) == 3
    assert [event.epoch for event in stream] == [2, 3, 4]


def test_trainer_emits_lifecycle_events():
    dataset = make_xor(n_samples=60, seed=0)
    model = build_model()
    stream = EventStream()
    trainer = build_trainer(model, event_stream=stream)
    trainer.fit(
        dataset.X,
        dataset.y.astype(float),
        validation_data=(dataset.X, dataset.y.astype(float)),
        epochs=3,
        batch_size=16,
    )
    types = [event.event_type for event in stream]
    assert types[0] == EventType.RUN_STARTED
    assert types[-1] == EventType.RUN_COMPLETED
    assert types.count(EventType.EPOCH_STARTED) == 3
    assert types.count(EventType.EPOCH_COMPLETED) == 3
    assert types.count(EventType.VALIDATION_COMPLETED) == 3
    completed = stream.of_type(EventType.EPOCH_COMPLETED)[0]
    assert completed.payload["train_loss"] > 0
    assert completed.payload["parameter_norm"] > 0
    assert stream.events[0].payload["parameters"] == model.n_parameters


def test_failed_run_emits_failure_event():
    class RaisingLoss:
        def __call__(self, prediction, target):
            raise RuntimeError("failure")

    dataset = make_xor(n_samples=20, seed=0)
    model = build_model()
    stream = EventStream()
    trainer = Trainer(model, Adam(model.parameters(), 0.01), RaisingLoss(), event_stream=stream)
    with pytest.raises(RuntimeError):
        trainer.fit(dataset.X, dataset.y.astype(float), epochs=1, batch_size=8)
    assert stream.of_type(EventType.RUN_FAILED)[0].payload["error_type"] == "RuntimeError"
    assert trainer.status == "failed"


def test_early_stopping_emits_stopped_event():
    dataset = make_xor(n_samples=60, seed=0)
    model = build_model()
    stream = EventStream()
    trainer = build_trainer(
        model,
        event_stream=stream,
        callbacks=[EarlyStopping(monitor="val_loss", patience=1, min_delta=1e9)],
    )
    trainer.fit(
        dataset.X,
        dataset.y.astype(float),
        validation_data=(dataset.X, dataset.y.astype(float)),
        epochs=10,
        batch_size=16,
    )
    assert stream.of_type(EventType.RUN_STOPPED)


def test_batch_events_are_opt_in():
    dataset = make_xor(n_samples=40, seed=0)
    model = build_model()
    quiet = EventStream()
    build_trainer(model, event_stream=quiet).fit(
        dataset.X, dataset.y.astype(float), epochs=1, batch_size=8
    )
    assert not quiet.of_type(EventType.BATCH_COMPLETED)

    model = build_model()
    noisy = EventStream()
    policy = RecordingPolicy(batch_events=True)
    build_trainer(model, event_stream=noisy, recording_policy=policy).fit(
        dataset.X, dataset.y.astype(float), epochs=1, batch_size=8
    )
    batches = noisy.of_type(EventType.BATCH_COMPLETED)
    assert len(batches) == 5
    assert batches[0].payload["batch_size"] == 8


def test_recording_policy_validation_and_schedule():
    policy = RecordingPolicy(weights="every_epoch", gradients="every_n_epochs", every_n_epochs=2)
    assert policy.should_record("weights", 1)
    assert not policy.should_record("gradients", 1)
    assert policy.should_record("gradients", 2)
    assert not policy.should_record("activations", 1)
    with pytest.raises(ValueError):
        RecordingPolicy(weights="sometimes")
    with pytest.raises(ValueError):
        RecordingPolicy(every_n_epochs=0)
    with pytest.raises(ValueError):
        RecordingPolicy(max_snapshot_bytes=0)


def test_snapshot_store_prunes_and_rejects_oversized():
    store = SnapshotStore(max_bytes=100)
    small = Snapshot("weights", "w", 1, None, np.zeros(10, dtype=np.float64))  # 80 bytes
    assert store.add(small)
    second = Snapshot("weights", "w", 2, None, np.zeros(10, dtype=np.float64))
    assert store.add(second)
    assert len(store) == 1  # oldest pruned
    assert store.latest("weights").epoch == 2

    oversized = Snapshot("weights", "big", 3, None, np.zeros(1000))
    assert not store.add(oversized)
    assert store.skipped == 1


def test_snapshots_save_artifacts_with_checksums(tmp_path):
    store = SnapshotStore()
    snapshot = Snapshot("activations", "layer_1_ReLU", 2, None, np.arange(6.0))
    store.add(snapshot)
    metadata = store.save(tmp_path / "snapshots")
    record = metadata["snapshots"][0]
    assert record["checksum"] == snapshot.checksum
    assert record["shape"] == [6]
    assert (tmp_path / "snapshots" / "snapshots.json").exists()
    assert (tmp_path / "snapshots" / record["path"].split("/")[-1]).exists()


def test_trainer_captures_selected_snapshots():
    dataset = make_xor(n_samples=40, seed=0)
    model = build_model()
    policy = RecordingPolicy(
        weights="every_epoch",
        gradients="every_epoch",
        activations="every_epoch",
        activation_layers=[1],
    )
    trainer = build_trainer(model, recording_policy=policy)
    trainer.fit(dataset.X, dataset.y.astype(float), epochs=2, batch_size=8)
    n_parameter_tensors = len(model.named_parameters())
    assert len(trainer.snapshots.of_kind("weights")) == n_parameter_tensors * 2
    assert len(trainer.snapshots.of_kind("gradients")) == n_parameter_tensors * 2
    activations = trainer.snapshots.of_kind("activations")
    assert len(activations) == 2  # only the selected layer per epoch
    assert all(snapshot.name.startswith("layer_1_") for snapshot in activations)


def test_activation_capture_does_not_mutate_model_state():
    dataset = make_xor(n_samples=40, seed=0)
    model = Sequential([Dense(2, 4, seed=0), BatchNorm1d(4), ReLU(), Dense(4, 1, seed=1)])
    trainer = build_trainer(model, recording_policy=RecordingPolicy(activations="every_epoch"))
    model.train()
    model(np.zeros((8, 2)))  # initialise running statistics
    before = {name: value.copy() for name, value in model.state_dict().items()}
    running_mean = model.layers[1].running_mean.copy()
    running_var = model.layers[1].running_var.copy()
    trainer._capture_activations(dataset.X, epoch=1)
    after = model.state_dict()
    for name, value in before.items():
        assert np.array_equal(after[name], value)
    assert np.array_equal(model.layers[1].running_mean, running_mean)
    assert np.array_equal(model.layers[1].running_var, running_var)


def test_rendering_history_and_snapshots_is_read_only():
    from research_workbench.visualization import (
        plot_activation_histograms,
        plot_decision_boundary,
        plot_training_history,
    )

    dataset = make_xor(n_samples=80, seed=0)
    model = build_model()
    policy = RecordingPolicy(activations="every_epoch", weights="every_epoch")
    trainer = build_trainer(model, recording_policy=policy)
    history = trainer.fit(
        dataset.X,
        dataset.y.astype(float),
        validation_data=(dataset.X, dataset.y.astype(float)),
        epochs=2,
        batch_size=16,
    )

    before = {name: value.copy() for name, value in model.state_dict().items()}
    plot_training_history(history)
    latest_activations = {}
    for snapshot in trainer.snapshots.of_kind("activations"):
        latest_activations[snapshot.name] = snapshot.values
    plot_activation_histograms(latest_activations)
    plot_decision_boundary(model, dataset.X, dataset.y, resolution=20)
    after = model.state_dict()

    for name, value in before.items():
        assert np.array_equal(after[name], value)


def test_event_schema_version_and_roundtrip():
    from research_workbench.training import EventStream, EventType, TrainingEvent

    stream = EventStream()
    event = stream.emit(EventType.EPOCH_COMPLETED, "run", epoch=1)
    payload = event.to_dict()
    assert payload["schema_version"] == 1
    assert TrainingEvent.from_dict(payload).schema_version == 1
    legacy = dict(payload)
    legacy.pop("schema_version")
    assert TrainingEvent.from_dict(legacy).schema_version == 1
    with pytest.raises(ValueError):
        TrainingEvent.from_dict({**payload, "schema_version": 2})


def test_snapshot_metadata_has_schema_version(tmp_path):
    from research_workbench.training import Snapshot, SnapshotStore

    store = SnapshotStore()
    store.add(Snapshot("weights", "w", 1, None, np.zeros(2)))
    metadata = store.save(tmp_path / "snapshots")
    assert metadata["schema_version"] == 1
    assert metadata["snapshots"][0]["schema_version"] == 1
