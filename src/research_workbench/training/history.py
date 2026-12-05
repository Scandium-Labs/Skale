"""Training history container and plotting hook."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["History"]


@dataclass(slots=True)
class History:
    """Everything recorded during a training run.

    Metrics are stored under ``train_<name>`` and ``val_<name>`` keys.  Keeping
    raw lists (rather than only smoothed values) preserves the evidence needed by
    the diagnostics engine.
    """

    epochs: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)
    gradient_norm: list[float] = field(default_factory=list)
    parameter_norm: list[float] = field(default_factory=list)
    epoch_time: list[float] = field(default_factory=list)
    metrics: dict[str, list[float]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def record(self, **values: Any) -> None:
        for key, value in values.items():
            if key == "metrics":
                for name, metric_value in value.items():
                    self.metrics.setdefault(name, []).append(float(metric_value))
            elif hasattr(self, key):
                getattr(self, key).append(value)
            else:
                self.metrics.setdefault(key, []).append(float(value))

    @property
    def n_epochs(self) -> int:
        return len(self.epochs)

    def best_epoch(self, metric: str = "val_loss", mode: str = "min") -> int:
        values = self.metrics.get(metric) if metric in self.metrics else getattr(self, metric, None)
        if not values:
            raise ValueError(f"metric {metric!r} is not recorded")
        import numpy as np

        index = int(np.argmin(values) if mode == "min" else np.argmax(values))
        return self.epochs[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs": list(self.epochs),
            "train_loss": list(self.train_loss),
            "val_loss": list(self.val_loss),
            "learning_rate": list(self.learning_rate),
            "gradient_norm": list(self.gradient_norm),
            "parameter_norm": list(self.parameter_norm),
            "epoch_time": list(self.epoch_time),
            "metrics": {name: list(values) for name, values in self.metrics.items()},
            "warnings": list(self.warnings),
        }

    def plot(self, **kwargs):
        """Convenience wrapper around :func:`visualization.plot_training_history`."""

        from ..visualization.loss_curves import plot_training_history

        return plot_training_history(self, **kwargs)

    def summary(self) -> str:
        if not self.epochs:
            return "History: no epochs recorded."
        lines = [
            f"History: {self.n_epochs} epochs",
            f"  final train loss: {self.train_loss[-1]:.6f}",
        ]
        if self.val_loss:
            lines.append(f"  final val loss:   {self.val_loss[-1]:.6f}")
            best = self.best_epoch("val_loss")
            lines.append(f"  best val epoch:   {best} ({min(self.val_loss):.6f})")
        if self.gradient_norm:
            lines.append(
                f"  grad norm range:  {min(self.gradient_norm):.3g} – {max(self.gradient_norm):.3g}"
            )
        return "\n".join(lines)
