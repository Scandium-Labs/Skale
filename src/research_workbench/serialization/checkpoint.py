"""Versioned, data-only training checkpoints (``.rwcheckpoint``).

Inference archives (:mod:`.archive`) and training checkpoints are deliberately
separate artifacts. A checkpoint stores everything required to *resume*
training: model parameters, optimizer state, a step/epoch counter and caller
metadata. It never stores pickled objects or executable payloads.

Layout of a ``.rwcheckpoint`` file (a ZIP container)::

    manifest.json          schema version, provenance, optimizer-state schema
    arrays.npz             model parameters and optimizer arrays
    checksums.json         SHA-256 of the manifest and arrays
"""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .._version import __version__
from ..exceptions import ModelArchiveError
from ..training.checkpoint import Checkpoint
from ._io import atomic_zip_write, json_bytes, loads_json, sha256_hex
from ._npz import validate_element_budget, validate_npz_payload

__all__ = ["save_checkpoint", "load_checkpoint", "CHECKPOINT_SCHEMA_VERSION"]

CHECKPOINT_SCHEMA_VERSION = 1
_ALLOWED_ENTRIES = {"manifest.json", "arrays.npz", "checksums.json"}
_SCALAR_TYPES = (int, float, bool, str, type(None))


def _encode_optimizer_state(state: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays: dict[str, np.ndarray] = {}
    schema: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, np.ndarray):
            arrays[f"opt::{key}"] = value
            schema[key] = {"kind": "array", "shape": list(value.shape), "dtype": str(value.dtype)}
        elif isinstance(value, list):
            if not all(isinstance(item, np.ndarray) for item in value):
                raise ModelArchiveError(f"unsupported list in optimizer state for {key!r}")
            for index, item in enumerate(value):
                arrays[f"opt::{key}::{index}"] = item
            schema[key] = {
                "kind": "list",
                "length": len(value),
                "shapes": [list(item.shape) for item in value],
                "dtypes": [str(item.dtype) for item in value],
            }
        elif isinstance(value, _SCALAR_TYPES):
            schema[key] = {"kind": "scalar", "value": value}
        else:
            raise ModelArchiveError(f"unsupported optimizer state value for {key!r}")
    return arrays, schema


def _decode_optimizer_state(
    arrays: dict[str, np.ndarray], schema: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(schema, dict):
        raise ModelArchiveError("optimizer-state schema must be a JSON object")
    state: dict[str, Any] = {}
    for key, record in schema.items():
        if not isinstance(record, dict):
            raise ModelArchiveError(f"invalid optimizer-state record for {key!r}")
        kind = record.get("kind")
        if kind == "array":
            name = f"opt::{key}"
            if name not in arrays:
                raise ModelArchiveError(f"missing optimizer array {name!r}")
            array = arrays[name]
            if list(array.shape) != [int(dim) for dim in record.get("shape", [])]:
                raise ModelArchiveError(f"shape mismatch for optimizer array {key!r}")
            state[key] = array
        elif kind == "list":
            length = int(record.get("length", -1))
            if length < 0:
                raise ModelArchiveError(f"invalid list length for optimizer state {key!r}")
            items = []
            for index in range(length):
                name = f"opt::{key}::{index}"
                if name not in arrays:
                    raise ModelArchiveError(f"missing optimizer array {name!r}")
                items.append(arrays[name])
            state[key] = items
        elif kind == "scalar":
            state[key] = record.get("value")
        else:
            raise ModelArchiveError(f"unsupported optimizer-state kind {kind!r}")
    return state


def save_checkpoint(
    path: str | Path,
    model,
    optimizer=None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save model parameters and optimizer state as a safe ``.rwcheckpoint``."""

    model_state = model.state_dict()
    parameters = {
        name: {"shape": list(array.shape), "dtype": str(array.dtype)}
        for name, array in model_state.items()
    }
    optimizer_arrays: dict[str, np.ndarray] = {}
    optimizer_schema: dict[str, Any] = {}
    if optimizer is not None:
        optimizer_arrays, optimizer_schema = _encode_optimizer_state(optimizer.state_dict())
    payload = {f"model::{name}": array for name, array in model_state.items()}
    payload.update(optimizer_arrays)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **payload)
    arrays_bytes = buffer.getvalue()
    manifest = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "package_version": __version__,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metadata": dict(metadata or {}),
        "model_parameters": parameters,
        "optimizer_state": optimizer_schema,
    }
    entries = {
        "manifest.json": json_bytes("manifest.json", manifest),
        "arrays.npz": arrays_bytes,
    }
    checksums = {name: sha256_hex(data) for name, data in entries.items()}
    entries["checksums.json"] = json_bytes("checksums.json", checksums)
    path = Path(path)
    atomic_zip_write(path, entries)
    return path


def _read_archive(
    path: Path,
    max_archive_bytes: int,
    max_entries: int,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    if not path.exists():
        raise ModelArchiveError(f"checkpoint not found: {path}")
    if path.stat().st_size > max_archive_bytes:
        raise ModelArchiveError("checkpoint exceeds the maximum size")
    if expected_sha256 is not None:
        actual = sha256_hex(path.read_bytes())
        if actual != expected_sha256.lower():
            raise ModelArchiveError("file SHA-256 mismatch")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ModelArchiveError("checkpoint is not a valid ZIP file") from exc
    with archive:
        names = archive.namelist()
        if len(names) > max_entries:
            raise ModelArchiveError("checkpoint contains too many entries")
        if len(set(names)) != len(names):
            raise ModelArchiveError("checkpoint contains duplicate entries")
        for name in names:
            if name not in _ALLOWED_ENTRIES:
                raise ModelArchiveError(f"unexpected checkpoint entry: {name!r}")
            if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                raise ModelArchiveError("checkpoint contains a path traversal entry")
        if set(names) != _ALLOWED_ENTRIES:
            raise ModelArchiveError("checkpoint is missing required entries")
        total_size = sum(info.file_size for info in archive.infolist())
        if total_size > max_archive_bytes:
            raise ModelArchiveError("checkpoint uncompressed size exceeds the limit")
        raw = {name: archive.read(name) for name in _ALLOWED_ENTRIES}
    checksums = loads_json("checksums.json", raw["checksums.json"])
    if not isinstance(checksums, dict):
        raise ModelArchiveError("checksums must be a JSON object")
    if not isinstance(checksums.get("arrays.npz"), str):
        raise ModelArchiveError("checksums must include arrays.npz")
    for name in ("manifest.json", "arrays.npz"):
        expected = checksums.get(name)
        if expected is None:
            continue
        if not isinstance(expected, str) or sha256_hex(raw[name]) != expected:
            raise ModelArchiveError(f"checksum mismatch for {name}")
    manifest = loads_json("manifest.json", raw["manifest.json"])
    arrays_bytes = raw["arrays.npz"]
    if not isinstance(manifest, dict):
        raise ModelArchiveError("manifest must be a JSON object")
    if manifest.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ModelArchiveError(f"unsupported checkpoint version: {manifest.get('schema_version')}")
    return {"manifest": manifest, "arrays_bytes": arrays_bytes}


def _expected_array_table(manifest: dict[str, Any]) -> dict[str, Any]:
    """Derive the inner-NPZ entry table from the checkpoint manifest."""

    expected: dict[str, Any] = {}
    model_parameters = manifest.get("model_parameters", {})
    if not isinstance(model_parameters, dict):
        raise ModelArchiveError("checkpoint model-parameter table must be a JSON object")
    for name, record in model_parameters.items():
        if not isinstance(record, dict):
            raise ModelArchiveError(f"invalid checkpoint parameter record for {name!r}")
        expected[f"model::{name}"] = record
    optimizer_state = manifest.get("optimizer_state", {})
    if not isinstance(optimizer_state, dict):
        raise ModelArchiveError("optimizer-state schema must be a JSON object")
    for key, record in optimizer_state.items():
        if not isinstance(record, dict):
            raise ModelArchiveError(f"invalid optimizer-state record for {key!r}")
        kind = record.get("kind")
        if kind == "array":
            expected[f"opt::{key}"] = record
        elif kind == "list":
            try:
                length = int(record.get("length", -1))
            except (TypeError, ValueError) as exc:
                raise ModelArchiveError(f"invalid list length for optimizer state {key!r}") from exc
            shapes = record.get("shapes", [])
            dtypes = record.get("dtypes", [])
            if (
                length < 0
                or not isinstance(shapes, list)
                or not isinstance(dtypes, list)
                or len(shapes) != length
                or len(dtypes) != length
            ):
                raise ModelArchiveError(f"invalid list schema for optimizer state {key!r}")
            for index in range(length):
                expected[f"opt::{key}::{index}"] = {
                    "shape": shapes[index],
                    "dtype": dtypes[index],
                }
        elif kind == "scalar":
            continue
        else:
            raise ModelArchiveError(f"unsupported optimizer-state kind {kind!r}")
    return expected


def _load_arrays(
    arrays_bytes: bytes,
    expected: dict[str, Any],
    max_decompressed_bytes: int,
) -> dict[str, np.ndarray]:
    validate_npz_payload(
        arrays_bytes,
        expected,
        max_decompressed_bytes,
        kind="checkpoint",
    )
    try:
        with np.load(io.BytesIO(arrays_bytes), allow_pickle=False) as arrays:
            state = {name: arrays[name] for name in arrays.files}
    except (ValueError, OSError) as exc:
        raise ModelArchiveError(f"array data is unreadable: {exc}") from exc
    for name, array in state.items():
        if array.dtype.hasobject:
            raise ModelArchiveError("object arrays are not allowed")
        if name.startswith(("model::", "opt::")) and not np.issubdtype(array.dtype, np.floating):
            raise ModelArchiveError(
                f"unsupported dtype {array.dtype} for parameter {name!r}; only floating dtypes are allowed"
            )
    return state


def load_checkpoint(
    path: str | Path,
    model=None,
    optimizer=None,
    max_archive_bytes: int = 200_000_000,
    max_entries: int = 1000,
    max_decompressed_bytes: int = 1_000_000_000,
    max_elements: int = 100_000_000,
    expected_sha256: str | None = None,
) -> Checkpoint:
    """Load a safe checkpoint and optionally restore model/optimizer state.

    ``max_decompressed_bytes`` bounds the total uncompressed size of the inner
    ``arrays.npz`` payload and ``max_elements`` bounds declared parameter
    elements; both are checked before NumPy materialises any array.
    ``expected_sha256`` optionally pins the complete file digest.
    """

    payload = _read_archive(
        Path(path),
        max_archive_bytes,
        max_entries,
        expected_sha256=expected_sha256,
    )
    manifest = payload["manifest"]
    expected = _expected_array_table(manifest)
    validate_element_budget(expected, max_elements, kind="checkpoint")
    arrays = _load_arrays(payload["arrays_bytes"], expected, max_decompressed_bytes)
    model_state = {
        name.removeprefix("model::"): array
        for name, array in arrays.items()
        if name.startswith("model::")
    }
    expected = manifest.get("model_parameters", {})
    if not isinstance(expected, dict) or set(model_state) != set(expected):
        raise ModelArchiveError("checkpoint model-parameter table mismatch")
    for name, array in model_state.items():
        record = expected[name]
        if list(array.shape) != [int(dim) for dim in record.get("shape", [])]:
            raise ModelArchiveError(f"shape mismatch for parameter {name!r}")
        if str(array.dtype) != str(record.get("dtype")):
            raise ModelArchiveError(f"dtype mismatch for parameter {name!r}")
    optimizer_state = _decode_optimizer_state(arrays, manifest.get("optimizer_state", {}))
    if model is not None and model_state:
        try:
            model.load_state_dict(model_state)
        except (KeyError, ValueError, TypeError) as exc:
            raise ModelArchiveError(f"parameter validation failed: {exc}") from exc
    if optimizer is not None and optimizer_state:
        _apply_optimizer_state(optimizer, optimizer_state)
    metadata = manifest.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ModelArchiveError("checkpoint metadata must be a JSON object")
    return Checkpoint(model_state, dict(metadata), optimizer_state or None)


def _apply_optimizer_state(optimizer, state: dict[str, Any]) -> None:
    if not isinstance(state, dict):
        raise ModelArchiveError("optimizer state must be a mapping")
    allowed: frozenset[str] = getattr(optimizer, "STATE_KEYS", frozenset())
    unknown = sorted(set(state) - set(allowed))
    if unknown:
        raise ModelArchiveError(
            f"unexpected optimizer state keys: {unknown}; allowed keys are {sorted(allowed)}"
        )
    for key, value in state.items():
        current = getattr(optimizer, key)
        if isinstance(current, np.ndarray):
            if (
                not isinstance(value, np.ndarray)
                or value.shape != current.shape
                or not np.issubdtype(value.dtype, np.floating)
                or not np.all(np.isfinite(value))
            ):
                raise ModelArchiveError(f"invalid optimizer state for {key!r}")
        elif isinstance(current, list):
            if (
                not isinstance(value, list)
                or len(value) != len(current)
                or any(
                    not isinstance(stored, np.ndarray)
                    or stored.shape != actual.shape
                    or not np.issubdtype(stored.dtype, np.floating)
                    or not np.all(np.isfinite(stored))
                    for stored, actual in zip(value, current, strict=True)
                )
            ):
                raise ModelArchiveError(f"invalid optimizer state for {key!r}")
        elif isinstance(current, bool):
            raise ModelArchiveError(f"unsupported optimizer state attribute {key!r}")
        elif isinstance(current, int):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ModelArchiveError(f"invalid scalar optimizer state for {key!r}")
        elif isinstance(current, float):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
            ):
                raise ModelArchiveError(f"invalid scalar optimizer state for {key!r}")
        else:
            raise ModelArchiveError(f"unsupported optimizer state attribute {key!r}")
    for key, value in state.items():
        setattr(optimizer, key, value)
