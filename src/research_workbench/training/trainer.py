"""Training loop with full instrumentation.

The trainer deliberately exposes the sequence it performs:

    forward → loss → backward → (gradient clipping) → optimizer step

and records loss, gradient norms and parameter norms every epoch.  Nothing is
hidden behind a high-level ``fit`` that computes all of this in an opaque
extension.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable

import numpy as np

from ..exceptions import DataError
from ..neural_networks.optimizers import clip_grad_norm
from ..neural_networks.sequential import Sequential
from ..neural_networks.targets import align_target
from ..neural_networks.tensor import Tensor, no_grad
from .callbacks import Callback
from .events import EventStream, EventType
from .history import History
from .recording import RecordingPolicy, Snapshot, SnapshotStore

__all__ = ["Trainer"]


class Trainer:
    """Mini-batch training for :class:`Sequential` models.

    Parameters
    ----------
    model:
        Any module with ``parameters()``, ``state_dict()`` and a call operator.
    optimizer:
        An optimiser from ``neural_networks.optimizers``.
    loss:
        A differentiable loss module.
    metrics:
        Optional ``{name: fn(y_true, y_pred)}``.  Predictions are NumPy arrays.
    callbacks:
        Sequence of :class:`Callback` instances.
    grad_clip:
        Optional global gradient-norm limit.
    seed:
        Seed for batch shuffling.
    event_stream:
        Optional :class:`EventStream`.  A stream is created by default so every
        run is observable; pass a shared stream to aggregate runs.
    recording_policy:
        Optional :class:`RecordingPolicy`.  Detailed snapshots are off by
        default because they cost memory.
    run_id:
        Optional explicit run identifier.  A new one is generated per fit
        otherwise.
    """

    def __init__(
        self,
        model,
        optimizer,
        loss,
        metrics: dict[str, Callable] | None = None,
        callbacks: list[Callback] | None = None,
        grad_clip: float | None = None,
        seed: int | None = None,
        event_stream: EventStream | None = None,
        recording_policy: RecordingPolicy | None = None,
        run_id: str | None = None,
    ) -> None:
        if grad_clip is not None and grad_clip <= 0:
            raise ValueError("grad_clip must be positive")
        self.model = model
        self.optimizer = optimizer
        self.loss = loss
        self.metrics = metrics or {}
        self.callbacks = list(callbacks or [])
        self.grad_clip = grad_clip
        self.rng = np.random.default_rng(seed)
        self.history = History()
        self.stop_training = False
        self.status = "idle"
        self.last_error: Exception | None = None
        self.event_stream = event_stream if event_stream is not None else EventStream()
        self.recording_policy = recording_policy or RecordingPolicy()
        self.run_id = run_id
        self.snapshots = SnapshotStore(self.recording_policy.max_snapshot_bytes)

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        epochs: int = 100,
        batch_size: int = 32,
        shuffle: bool = True,
        verbose: int = 0,
    ) -> History:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different numbers of rows")
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        self.history = History()
        self.stop_training = False
        self.status = "running"
        self.last_error = None
        if self.run_id is None:
            self.run_id = f"run_{uuid.uuid4().hex[:12]}"
        self.snapshots = SnapshotStore(self.recording_policy.max_snapshot_bytes)
        self._emit(
            EventType.RUN_STARTED,
            n_samples=int(X_arr.shape[0]),
            n_features=int(X_arr.shape[1]),
            epochs=epochs,
            batch_size=batch_size,
            model=type(self.model).__name__,
            parameters=int(getattr(self.model, "n_parameters", 0)),
            recording_policy=self.recording_policy.to_dict(),
        )
        try:
            result = self._run_fit(
                X_arr, y_arr, validation_data, epochs, batch_size, shuffle, verbose
            )
        except Exception as exc:
            self.status = "failed"
            self.last_error = exc
            self._emit(
                EventType.RUN_FAILED,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise
        self.status = "stopped" if self.stop_training else "completed"
        final_event = EventType.RUN_STOPPED if self.stop_training else EventType.RUN_COMPLETED
        self._emit(
            final_event,
            epochs_completed=len(self.history.epochs),
            best_val_loss=min(self.history.val_loss) if self.history.val_loss else None,
            status=self.status,
        )
        return result

    def _run_fit(
        self,
        X_arr: np.ndarray,
        y_arr: np.ndarray,
        validation_data,
        epochs: int,
        batch_size: int,
        shuffle: bool,
        verbose: int,
    ) -> History:
        for callback in self.callbacks:
            callback.on_train_begin(self)

        n_samples = X_arr.shape[0]
        step = 0
        for epoch in range(1, epochs + 1):
            started = time.perf_counter()
            self.model.train()
            self._emit(
                EventType.EPOCH_STARTED,
                epoch=epoch,
                n_batches=int(np.ceil(n_samples / batch_size)),
            )
            order = self.rng.permutation(n_samples) if shuffle else np.arange(n_samples)
            grad_norms: list[float] = []
            batch_losses: list[float] = []

            for start in range(0, n_samples, batch_size):
                indices = order[start : start + batch_size]
                X_batch = Tensor(X_arr[indices])
                self.optimizer.zero_grad()
                predictions = self.model(X_batch)
                batch_target = align_target(predictions, Tensor(y_arr[indices]))
                loss = self.loss(predictions, batch_target)
                loss.backward()
                if self.grad_clip is not None:
                    clip_grad_norm(self.model.parameters(), self.grad_clip)
                    grad_norms.append(_gradient_norm(self.model.parameters()))
                else:
                    grad_norms.append(_gradient_norm(self.model.parameters()))
                self.optimizer.step()
                batch_losses.append(float(loss.data))
                step += 1
                if self.recording_policy.batch_events:
                    self._emit(
                        EventType.BATCH_COMPLETED,
                        epoch=epoch,
                        step=step,
                        loss=float(loss.data),
                        batch_size=int(indices.size),
                    )

            train_loss = float(np.average(batch_losses))
            val_loss = None
            logs: dict[str, float | int] = {"epoch": epoch, "train_loss": train_loss}
            if validation_data is not None:
                val_X, val_y = validation_data
                val_loss = self.evaluate(val_X, val_y)["loss"]
                logs["val_loss"] = val_loss

            train_metrics = self._metrics(X_arr, y_arr)
            for name, value in train_metrics.items():
                self.history.metrics.setdefault(f"train_{name}", []).append(value)
                logs[f"train_{name}"] = value
            if validation_data is not None:
                val_metrics = self._metrics(
                    np.asarray(validation_data[0], float), np.asarray(validation_data[1], float)
                )
                for name, value in val_metrics.items():
                    self.history.metrics.setdefault(f"val_{name}", []).append(value)
                    logs[f"val_{name}"] = value

            elapsed = time.perf_counter() - started
            self.history.epochs.append(epoch)
            self.history.train_loss.append(train_loss)
            if val_loss is not None:
                self.history.val_loss.append(val_loss)
            self.history.learning_rate.append(float(self.optimizer.learning_rate))
            self.history.gradient_norm.append(float(np.mean(grad_norms)))
            self.history.parameter_norm.append(_parameter_norm(self.model.parameters()))
            self.history.epoch_time.append(elapsed)

            if validation_data is not None:
                self._emit(
                    EventType.VALIDATION_COMPLETED,
                    epoch=epoch,
                    val_loss=val_loss,
                    metrics={
                        name: value for name, value in logs.items() if name.startswith("val_")
                    },
                )

            self._capture_snapshots(X_arr, epoch)

            if verbose and (verbose == 1 or epoch % verbose == 0):
                message = f"epoch {epoch:3d}  train={train_loss:.6f}"
                if val_loss is not None:
                    message += f"  val={val_loss:.6f}"
                print(message)

            self._emit(
                EventType.EPOCH_COMPLETED,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                learning_rate=float(self.optimizer.learning_rate),
                gradient_norm=float(np.mean(grad_norms)),
                parameter_norm=float(_parameter_norm(self.model.parameters())),
                duration=float(elapsed),
                metrics={
                    name: value
                    for name, value in logs.items()
                    if name not in {"epoch", "train_loss", "val_loss"}
                },
            )

            for callback in self.callbacks:
                callback.on_epoch_end(self, logs)
            if self.stop_training:
                break

        for callback in self.callbacks:
            callback.on_train_end(self)
        return self.history

    # ------------------------------------------------------------- observability
    def _emit(
        self, event_type: str, *, epoch: int | None = None, step: int | None = None, **payload
    ):
        return self.event_stream.emit(
            event_type, self.run_id or "run_unassigned", epoch=epoch, step=step, **payload
        )

    def _capture_snapshots(self, X_arr: np.ndarray, epoch: int) -> None:
        policy = self.recording_policy
        if policy.should_record("weights", epoch):
            for name, parameter in self.model.named_parameters():
                self._store_snapshot("weights", name, parameter.data, epoch)
        if policy.should_record("gradients", epoch):
            for name, parameter in self.model.named_parameters():
                if parameter.grad is not None:
                    self._store_snapshot("gradients", name, parameter.grad, epoch)
        if policy.should_record("activations", epoch):
            self._capture_activations(X_arr, epoch)

    def _capture_activations(self, X_arr: np.ndarray, epoch: int) -> None:
        layers = getattr(self.model, "layers", None)
        if not layers:
            return
        policy = self.recording_policy
        sample = X_arr[: policy.activation_sample_size]
        was_training = self.model.training
        self.model.eval()
        try:
            with no_grad():
                current = Tensor(sample)
                for index, layer in enumerate(layers):
                    current = layer(current)
                    if policy.layer_selected(index):
                        name = f"layer_{index}_{type(layer).__name__}"
                        self._store_snapshot("activations", name, current.data, epoch)
        finally:
            if was_training:
                self.model.train()

    def _store_snapshot(self, kind: str, name: str, values: np.ndarray, epoch: int) -> None:
        snapshot = Snapshot(kind=kind, name=name, epoch=epoch, step=None, values=values)
        if not self.snapshots.add(snapshot):
            message = (
                f"snapshot {kind}:{name} at epoch {epoch} exceeded the "
                f"{self.recording_policy.max_snapshot_bytes}-byte budget"
            )
            if message not in self.history.warnings:
                self.history.warnings.append(message)

    def snapshot_summary(self) -> dict:
        return self.snapshots.to_dict()

    # -------------------------------------------------------------- evaluate
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """Loss and metrics on a split, computed in inference mode."""

        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        was_training = self.model.training
        self.model.eval()
        try:
            with no_grad():
                predictions = self.model(Tensor(X_arr))
                targets = align_target(predictions, Tensor(y_arr))
                loss = float(self.loss(predictions, targets).data)
                prediction_array = predictions.data
        finally:
            if was_training:
                self.model.train()
        result = {"loss": loss}
        for name, metric in self.metrics.items():
            try:
                result[name] = float(metric(y_arr, prediction_array))
            except Exception as exc:  # metrics should not crash training
                result[name] = float("nan")
                self.history.warnings.append(f"metric {name!r} failed: {exc}")
        return result

    # ------------------------------------------------------------- internals
    def _metrics(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        if not self.metrics:
            return {}
        was_training = self.model.training
        self.model.eval()
        try:
            with no_grad():
                predictions = self.model(Tensor(X)).data
        finally:
            if was_training:
                self.model.train()
        values: dict[str, float] = {}
        for name, metric in self.metrics.items():
            try:
                values[name] = float(metric(y, predictions))
            except Exception:
                values[name] = float("nan")
        return values


def _gradient_norm(parameters) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(np.sum(parameter.grad * parameter.grad))
    return float(np.sqrt(total))


def _parameter_norm(parameters) -> float:
    total = 0.0
    for parameter in parameters:
        total += float(np.sum(parameter.data * parameter.data))
    return float(np.sqrt(total))


def as_model(module) -> Sequential:
    """Small convenience to keep type checkers and summaries happy."""

    return module
