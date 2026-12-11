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
    "split_manifest",
    "compare_split_manifests",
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


def split_manifest(
    splits: dict[str, tuple[np.ndarray, np.ndarray | None]],
    seed: int,
) -> dict[str, object]:
    """Describe each split by size, feature count, hash and class counts.

    ``splits`` maps a split name (``train``, ``validation``, ``test``) to
    ``(X, y)`` arrays.  Class counts are included only when the target has at
    most 20 distinct values; continuous targets only get count/min/max.
    """

    manifest: dict[str, object] = {"seed": int(seed), "splits": {}}
    for name, (X, y) in splits.items():
        X_arr = np.asarray(X, dtype=float)
        y_arr = None if y is None else np.asarray(y)
        entry: dict[str, object] = {
            "n_samples": int(X_arr.shape[0]),
            "n_features": int(X_arr.shape[1]) if X_arr.ndim == 2 else None,
            "dataset_hash": dataset_hash(X_arr, y_arr),
        }
        if y_arr is not None:
            entry["target_shape"] = list(y_arr.shape)
            if y_arr.ndim == 1:
                unique, counts = np.unique(y_arr, return_counts=True)
                if unique.size <= 20:
                    entry["class_counts"] = {
                        str(label): int(count) for label, count in zip(unique, counts, strict=True)
                    }
                else:
                    entry["target_min"] = float(np.min(y_arr.astype(float)))
                    entry["target_max"] = float(np.max(y_arr.astype(float)))
        manifest["splits"][name] = entry  # type: ignore[index]
    return manifest


def compare_split_manifests(
    left: dict[str, object],
    right: dict[str, object],
) -> dict[str, object]:
    """Compare two split manifests field by field.

    Returns per-split differences in hash, sample count and class counts.  A
    difference means the runs are not directly comparable under the same split.
    """

    left_splits = left.get("splits") if isinstance(left, dict) else None
    right_splits = right.get("splits") if isinstance(right, dict) else None
    if not isinstance(left_splits, dict):
        left_splits = {}
    if not isinstance(right_splits, dict):
        right_splits = {}
    names = sorted(set(left_splits) | set(right_splits))
    differences: dict[str, object] = {}
    for name in names:
        left_entry = left_splits.get(name, {})
        right_entry = right_splits.get(name, {})
        fields = {}
        for field_name in ("dataset_hash", "n_samples", "class_counts"):
            if left_entry.get(field_name) != right_entry.get(field_name):
                fields[field_name] = {
                    "left": left_entry.get(field_name),
                    "right": right_entry.get(field_name),
                }
        if fields:
            differences[name] = fields
    return {
        "compatible": not differences,
        "differences": differences,
        "seed_left": left.get("seed") if isinstance(left, dict) else None,
        "seed_right": right.get("seed") if isinstance(right, dict) else None,
    }
