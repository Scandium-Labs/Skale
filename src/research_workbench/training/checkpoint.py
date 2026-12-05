"""Checkpointing without pickles.

Model parameters and optimizer state are stored as arrays in an ``.npz`` file;
metadata is stored as JSON inside the same archive.  This keeps checkpoints
inspectable and avoids arbitrary code execution on load.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..exceptions import ExperimentError

__all__ = ["save_checkpoint", "load_checkpoint", "Checkpoint"]


@dataclass(slots=True)
class Checkpoint:
    model_state: dict[str, np.ndarray]
    metadata: dict[str, Any]
    optimizer_state: dict[str, Any] | None = None


def save_checkpoint(
    path: str | Path,
    model,
    optimizer=None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"param::{name}": value for name, value in model.state_dict().items()}
    payload["__metadata__"] = np.array(json.dumps(metadata or {}))
    optimizer_state = optimizer.state_dict() if optimizer is not None else {}
    if optimizer_state:
        payload["__optimizer__"] = np.array(json.dumps(_encode_optimizer_state(optimizer_state)))
    np.savez_compressed(path, **payload)
    return path


def load_checkpoint(path: str | Path, model=None, optimizer=None) -> Checkpoint:
    path = Path(path)
    if not path.exists():
        raise ExperimentError(f"checkpoint not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        model_state = {
            key.removeprefix("param::"): archive[key].copy()
            for key in archive.files
            if key.startswith("param::")
        }
        metadata = (
            json.loads(str(archive["__metadata__"])) if "__metadata__" in archive.files else {}
        )
        optimizer_state = (
            _decode_optimizer_state(json.loads(str(archive["__optimizer__"])))
            if "__optimizer__" in archive.files
            else None
        )
    if model is not None and model_state:
        model.load_state_dict(model_state)
    if optimizer is not None and optimizer_state is not None:
        _apply_optimizer_state(optimizer, optimizer_state)
    return Checkpoint(model_state, metadata, optimizer_state)


def _encode_optimizer_state(state: dict[str, Any]) -> dict[str, Any]:
    encoded: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, np.ndarray):
            encoded[key] = {"__array__": value.tolist(), "shape": list(value.shape)}
        elif isinstance(value, list):
            encoded[key] = [
                {"__array__": item.tolist(), "shape": list(item.shape)}
                if isinstance(item, np.ndarray)
                else item
                for item in value
            ]
        else:
            encoded[key] = value
    return encoded


def _decode_optimizer_state(state: dict[str, Any]) -> dict[str, Any]:
    decoded: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, dict) and "__array__" in value:
            decoded[key] = np.array(value["__array__"]).reshape(value["shape"])
        elif isinstance(value, list):
            decoded[key] = [
                np.array(item["__array__"]).reshape(item["shape"])
                if isinstance(item, dict) and "__array__" in item
                else item
                for item in value
            ]
        else:
            decoded[key] = value
    return decoded


def _apply_optimizer_state(optimizer, state: dict[str, Any]) -> None:
    for key, value in state.items():
        if hasattr(optimizer, key):
            setattr(optimizer, key, value)
