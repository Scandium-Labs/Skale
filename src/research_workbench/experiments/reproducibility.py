"""Dataset hashing, seed control and reproducibility records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import environment_snapshot, set_seed

__all__ = [
    "dataset_hash",
    "config_snapshot",
    "reproducibility_record",
    "seed_everything",
    "ReproducibilityRecord",
]


def dataset_hash(X: np.ndarray, y: np.ndarray | None = None) -> str:
    """Content hash over shapes, dtypes and raw bytes.

    This identifies *values*, not provenance.  Two datasets with identical arrays
    hash the same even if their sources differ.
    """

    digest = hashlib.sha256()
    for array in (X, y):
        if array is None:
            digest.update(b"none")
            continue
        array = np.ascontiguousarray(array)
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def config_snapshot(config: dict[str, Any]) -> str:
    """Stable JSON representation of a configuration."""

    return json.dumps(config, sort_keys=True, default=str)


def seed_everything(seed: int) -> int:
    return set_seed(seed)


@dataclass(slots=True)
class ReproducibilityRecord:
    seed: int
    dataset_hash: str
    config_json: str
    environment: dict[str, Any]
    determinism: str = "best-effort"

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "dataset_hash": self.dataset_hash,
            "config_json": self.config_json,
            "environment": self.environment,
            "determinism": self.determinism,
        }

    def caveats(self) -> list[str]:
        return [
            "A seed does not guarantee bitwise reproducibility across hardware or BLAS versions.",
            "GPU kernels and multi-threaded reductions may reorder floating-point operations.",
            "Record the environment snapshot alongside results when comparing runs.",
        ]


def reproducibility_record(
    seed: int,
    X: np.ndarray,
    y: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
) -> ReproducibilityRecord:
    return ReproducibilityRecord(
        seed=seed,
        dataset_hash=dataset_hash(X, y),
        config_json=config_snapshot(config or {}),
        environment=environment_snapshot(),
    )
