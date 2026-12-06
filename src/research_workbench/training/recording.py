"""Configurable snapshot recording for training observability.

Snapshots are bounded, inspectable and separate from training state.  Rendering
functions consume snapshots; they must never recompute gradients or mutate the
model.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["RecordingPolicy", "Snapshot", "SnapshotStore", "SNAPSHOT_SCHEMA_VERSION"]

SNAPSHOT_SCHEMA_VERSION = 1


@dataclass(slots=True)
class RecordingPolicy:
    """Controls which internal states are captured during training.

    Expensive capture is opt-in.  ``weights``, ``gradients`` and ``activations``
    accept ``"off"``, ``"every_epoch"`` or ``"every_n_epochs"``.
    """

    weights: str = "off"
    gradients: str = "off"
    activations: str = "off"
    every_n_epochs: int = 1
    activation_layers: list[int] | None = None
    activation_sample_size: int = 32
    max_snapshot_bytes: int = 50_000_000
    batch_events: bool = False

    VALID_MODES = ("off", "every_epoch", "every_n_epochs")

    def __post_init__(self) -> None:
        for kind in ("weights", "gradients", "activations"):
            mode = getattr(self, kind)
            if mode not in self.VALID_MODES:
                raise ValueError(f"{kind} must be one of {self.VALID_MODES}, got {mode!r}")
        if self.every_n_epochs < 1:
            raise ValueError("every_n_epochs must be >= 1")
        if self.activation_sample_size < 1:
            raise ValueError("activation_sample_size must be >= 1")
        if self.max_snapshot_bytes < 1:
            raise ValueError("max_snapshot_bytes must be >= 1")

    def should_record(self, kind: str, epoch: int) -> bool:
        mode = getattr(self, kind)
        if mode == "off":
            return False
        if mode == "every_epoch":
            return True
        return epoch % self.every_n_epochs == 0

    def layer_selected(self, index: int) -> bool:
        return self.activation_layers is None or index in self.activation_layers

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": self.weights,
            "gradients": self.gradients,
            "activations": self.activations,
            "every_n_epochs": self.every_n_epochs,
            "activation_layers": self.activation_layers,
            "activation_sample_size": self.activation_sample_size,
            "max_snapshot_bytes": self.max_snapshot_bytes,
            "batch_events": self.batch_events,
        }


def _checksum(values: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode())
    digest.update(str(values.dtype).encode())
    digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "snapshot"


@dataclass(slots=True)
class Snapshot:
    kind: str
    name: str
    epoch: int
    step: int | None
    values: np.ndarray
    checksum: str = field(init=False)

    def __post_init__(self) -> None:
        self.values = np.array(self.values, copy=True)
        self.checksum = _checksum(self.values)

    @property
    def nbytes(self) -> int:
        return int(self.values.nbytes)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.values.shape)

    @property
    def dtype(self) -> str:
        return str(self.values.dtype)

    def metadata(self) -> dict[str, Any]:
        return {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "kind": self.kind,
            "name": self.name,
            "epoch": self.epoch,
            "step": self.step,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "nbytes": self.nbytes,
            "checksum": self.checksum,
        }


class SnapshotStore:
    """Bounded in-memory store with explicit pruning and artifact export."""

    def __init__(self, max_bytes: int = 50_000_000) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be >= 1")
        self.max_bytes = int(max_bytes)
        self._snapshots: deque[Snapshot] = deque()
        self.total_bytes = 0
        self.skipped = 0

    def add(self, snapshot: Snapshot) -> bool:
        if snapshot.nbytes > self.max_bytes:
            self.skipped += 1
            return False
        while self._snapshots and self.total_bytes + snapshot.nbytes > self.max_bytes:
            removed = self._snapshots.popleft()
            self.total_bytes -= removed.nbytes
        self._snapshots.append(snapshot)
        self.total_bytes += snapshot.nbytes
        return True

    def of_kind(self, kind: str) -> list[Snapshot]:
        return [snapshot for snapshot in self._snapshots if snapshot.kind == kind]

    def latest(self, kind: str, name: str | None = None) -> Snapshot | None:
        for snapshot in reversed(self._snapshots):
            if snapshot.kind != kind:
                continue
            if name is None or snapshot.name == name:
                return snapshot
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_bytes": self.max_bytes,
            "total_bytes": self.total_bytes,
            "n_snapshots": len(self._snapshots),
            "skipped": self.skipped,
            "snapshots": [snapshot.metadata() for snapshot in self._snapshots],
        }

    def save(self, directory: str | Path) -> dict[str, Any]:
        """Write every snapshot as ``.npz`` plus a metadata JSON file."""

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        for index, snapshot in enumerate(self._snapshots):
            filename = (
                f"{snapshot.kind}_{_safe_name(snapshot.name)}_e{snapshot.epoch}_{index:04d}.npz"
            )
            path = directory / filename
            np.savez_compressed(path, values=snapshot.values)
            record = snapshot.metadata()
            record["path"] = str(path)
            records.append(record)
        metadata = {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "max_bytes": self.max_bytes,
            "total_bytes": self.total_bytes,
            "skipped": self.skipped,
            "snapshots": records,
        }
        (directory / "snapshots.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata

    def __len__(self) -> int:
        return len(self._snapshots)

    def __iter__(self):
        return iter(self._snapshots)
