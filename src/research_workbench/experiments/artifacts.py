"""Artifact storage with checksums.

Large arrays and figures live on disk, never inside SQLite.  Each artifact is
identified by a SHA-256 checksum so that a report can prove which file it used.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..exceptions import ExperimentError

__all__ = [
    "Artifact",
    "artifact_checksum",
    "save_artifact",
    "save_array",
    "save_json",
    "verify_artifact",
]


@dataclass(slots=True)
class Artifact:
    path: str
    artifact_type: str
    checksum: str
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "artifact_type": self.artifact_type,
            "checksum": self.checksum,
            "size_bytes": self.size_bytes,
        }


def artifact_checksum(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_artifact(
    path: str | Path,
    data: Any,
    artifact_type: str | None = None,
) -> Artifact:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, np.ndarray):
        if path.suffix != ".npy":
            path = path.with_suffix(".npy")
        np.save(path, data)
        artifact_type = artifact_type or "array"
    elif isinstance(data, dict | list):
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        artifact_type = artifact_type or "json"
    elif hasattr(data, "savefig"):
        data.savefig(path)
        artifact_type = artifact_type or "figure"
    elif isinstance(data, str):
        path.write_text(data, encoding="utf-8")
        artifact_type = artifact_type or "text"
    else:
        raise ExperimentError(f"unsupported artifact type: {type(data).__name__}")
    if not path.exists():
        raise ExperimentError(f"artifact was not written: {path}")
    return Artifact(
        path=str(path),
        artifact_type=artifact_type or "binary",
        checksum=artifact_checksum(path),
        size_bytes=path.stat().st_size,
    )


def save_array(path: str | Path, array: np.ndarray) -> Artifact:
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, array=np.asarray(array))
    return Artifact(str(path), "array", artifact_checksum(path), path.stat().st_size)


def save_json(path: str | Path, payload: dict | list) -> Artifact:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return Artifact(str(path), "json", artifact_checksum(path), path.stat().st_size)


def verify_artifact(artifact: Artifact | dict[str, Any]) -> bool:
    """Check that an artifact exists and its checksum still matches."""

    payload = artifact.to_dict() if hasattr(artifact, "to_dict") else dict(artifact)
    path = Path(payload["path"])
    if not path.exists():
        return False
    return artifact_checksum(path) == payload["checksum"]
