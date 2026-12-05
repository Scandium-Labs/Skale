"""Training callbacks and early stopping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Callback", "EarlyStopping", "ProgressLogger"]


class Callback:
    """Hook interface.  Every method is optional."""

    def on_train_begin(self, trainer) -> None:
        pass

    def on_epoch_end(self, trainer, logs: dict) -> None:
        pass

    def on_train_end(self, trainer) -> None:
        pass


class EarlyStopping(Callback):
    """Stop when a monitored metric stops improving.

    Restoring the best weights is deliberately explicit: the callback snapshots
    parameters each time the metric improves, and restores them at the end of
    training.  That makes the "best checkpoint" reproducible.
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: str = "min",
        restore_best: bool = True,
    ) -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1")
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")
        self.monitor = monitor
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.restore_best = restore_best
        self.best: float | None = None
        self.best_epoch: int | None = None
        self.wait = 0
        self.stopped_epoch: int | None = None
        self._best_state: dict[str, np.ndarray] | None = None

    def on_train_begin(self, trainer) -> None:
        self.best = None
        self.best_epoch = None
        self.wait = 0
        self.stopped_epoch = None
        self._best_state = None

    def on_epoch_end(self, trainer, logs: dict) -> None:
        if self.monitor not in logs:
            return
        current = float(logs[self.monitor])
        improved = self.best is None or (
            current < self.best - self.min_delta
            if self.mode == "min"
            else current > self.best + self.min_delta
        )
        if improved:
            self.best = current
            self.best_epoch = int(logs.get("epoch", -1))
            self.wait = 0
            if self.restore_best:
                self._best_state = trainer.model.state_dict()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                trainer.stop_training = True
                self.stopped_epoch = int(logs.get("epoch", -1))
                trainer.history.warnings.append(
                    f"early stopping at epoch {self.stopped_epoch}: "
                    f"{self.monitor} did not improve for {self.patience} epochs"
                )

    def on_train_end(self, trainer) -> None:
        if self.restore_best and self._best_state is not None:
            trainer.model.load_state_dict(self._best_state)


@dataclass
class ProgressLogger(Callback):
    """Print one line per epoch (opt-in; the library is quiet by default)."""

    every: int = 1

    def on_epoch_end(self, trainer, logs: dict) -> None:
        epoch = int(logs.get("epoch", 0))
        if epoch % self.every:
            return
        parts = [
            f"epoch {epoch}",
            f"train={logs.get('train_loss', float('nan')):.5f}",
        ]
        if "val_loss" in logs:
            parts.append(f"val={logs['val_loss']:.5f}")
        print("  ".join(parts))
