"""Safe, versioned, data-only model archives.

Only a deliberately supported subset of ``Sequential`` layers is serializable in
this release. Archives contain JSON metadata and NumPy arrays, never pickled
objects or imported class names.

Layout of a ``.rwmodel`` file (a ZIP container)::

    manifest.json          schema version, provenance, parameter table
    architecture.json      ordered layer types and configuration
    arrays.npz             parameter arrays (``allow_pickle=False``)
    checksums.json         SHA-256 of ``arrays.npz``
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .._version import __version__
from ..exceptions import ModelArchiveError
from ..neural_networks import (
    ELU,
    GELU,
    Dense,
    Dropout,
    Embedding,
    Flatten,
    LayerNorm,
    LeakyReLU,
    ReLU,
    Sequential,
    Sigmoid,
    Softmax,
    Tanh,
)
from ._npz import validate_npz_payload

__all__ = ["save_model", "load_model", "ARCHIVE_SCHEMA_VERSION"]

ARCHIVE_SCHEMA_VERSION = 1
_ALLOWED_ENTRIES = {"manifest.json", "architecture.json", "arrays.npz", "checksums.json"}
_ACTIVATIONS = {
    "ReLU": ReLU,
    "LeakyReLU": LeakyReLU,
    "Sigmoid": Sigmoid,
    "Tanh": Tanh,
    "ELU": ELU,
    "GELU": GELU,
    "Softmax": Softmax,
    "Flatten": Flatten,
}
# Activations that accept an ``alpha`` constructor argument.
_ALPHA_ACTIVATIONS = {"LeakyReLU", "ELU"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_layer(entry: dict[str, Any]):
    layer_type = entry.get("type")
    config = entry.get("config", {})
    if not isinstance(layer_type, str) or not isinstance(config, dict):
        raise ModelArchiveError("invalid layer entry")
    if layer_type == "Dense":
        return Dense(
            int(config["in_features"]),
            int(config["out_features"]),
            bias=bool(config.get("bias", True)),
            initializer=config.get("initializer", "he_normal"),
        )
    if layer_type == "Dropout":
        return Dropout(float(config.get("p", 0.0)))
    if layer_type == "LayerNorm":
        return LayerNorm(int(config["normalized_shape"]), eps=float(config.get("eps", 1e-5)))
    if layer_type == "Embedding":
        return Embedding(int(config["num_embeddings"]), int(config["embedding_dim"]))
    if layer_type in _ACTIVATIONS:
        factory = _ACTIVATIONS[layer_type]
        if layer_type in _ALPHA_ACTIVATIONS:
            return factory(alpha=float(config.get("alpha", 1.0)))
        return factory()
    raise ModelArchiveError(f"unsupported layer operation: {layer_type!r}")


def save_model(
    model,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
    *,
    preprocessing: dict[str, Any] | None = None,
    class_labels: list[Any] | None = None,
) -> Path:
    """Save a supported ``Sequential`` model as a data-only ``.rwmodel`` archive."""

    if not isinstance(model, Sequential):
        raise ModelArchiveError("save_model currently supports Sequential models")
    architecture = []
    for layer in model.layers:
        config = layer.get_config() if hasattr(layer, "get_config") else {}
        architecture.append({"type": type(layer).__name__, "config": config})
    state = model.state_dict()
    parameters = {
        name: {"shape": list(array.shape), "dtype": str(array.dtype)}
        for name, array in state.items()
    }
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **state)  # type: ignore[arg-type]
    arrays_bytes = buffer.getvalue()
    manifest = {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "model_type": "Sequential",
        "package_version": __version__,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metadata": dict(metadata or {}),
        "preprocessing": dict(preprocessing or {}),
        "class_labels": list(class_labels) if class_labels is not None else None,
        "parameters": parameters,
    }
    checksums = {"arrays.npz": _sha256(arrays_bytes)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
        archive.writestr("architecture.json", json.dumps(architecture, indent=2, sort_keys=True))
        archive.writestr("checksums.json", json.dumps(checksums, indent=2, sort_keys=True))
        archive.writestr("arrays.npz", arrays_bytes)
    return path


def _read_archive(path: Path, max_archive_bytes: int, max_entries: int) -> dict[str, Any]:
    if not path.exists():
        raise ModelArchiveError(f"archive not found: {path}")
    if path.stat().st_size > max_archive_bytes:
        raise ModelArchiveError("archive exceeds the maximum size")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ModelArchiveError("archive is not a valid ZIP file") from exc
    with archive:
        names = archive.namelist()
        if len(names) > max_entries:
            raise ModelArchiveError("archive contains too many entries")
        if len(set(names)) != len(names):
            raise ModelArchiveError("archive contains duplicate entries")
        for name in names:
            if name not in _ALLOWED_ENTRIES:
                raise ModelArchiveError(f"unexpected archive entry: {name!r}")
            if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                raise ModelArchiveError("archive contains a path traversal entry")
        if set(names) != _ALLOWED_ENTRIES:
            raise ModelArchiveError("archive is missing required entries")
        total_size = sum(info.file_size for info in archive.infolist())
        if total_size > max_archive_bytes:
            raise ModelArchiveError("archive uncompressed size exceeds the limit")
        manifest = json.loads(archive.read("manifest.json"))
        architecture = json.loads(archive.read("architecture.json"))
        arrays_bytes = archive.read("arrays.npz")
        checksums = json.loads(archive.read("checksums.json"))
    if not isinstance(manifest, dict):
        raise ModelArchiveError("manifest must be a JSON object")
    if manifest.get("schema_version") != ARCHIVE_SCHEMA_VERSION:
        raise ModelArchiveError(f"unsupported archive version: {manifest.get('schema_version')}")
    if manifest.get("model_type") != "Sequential":
        raise ModelArchiveError(f"unsupported model type: {manifest.get('model_type')!r}")
    if not isinstance(architecture, list) or not architecture:
        raise ModelArchiveError("architecture must be a non-empty list")
    if not isinstance(checksums, dict):
        raise ModelArchiveError("checksums must be a JSON object")
    if _sha256(arrays_bytes) != checksums.get("arrays.npz"):
        raise ModelArchiveError("array checksum mismatch")
    return {
        "manifest": manifest,
        "architecture": architecture,
        "arrays_bytes": arrays_bytes,
    }


def _architecture_shapes(architecture: list[Any]) -> dict[str, list[int]]:
    """Derive the parameter table implied by the architecture, without building it."""

    shapes: dict[str, list[int]] = {}
    for index, entry in enumerate(architecture):
        if not isinstance(entry, dict):
            raise ModelArchiveError("invalid layer entry")
        layer_type = entry.get("type")
        config = entry.get("config", {})
        if not isinstance(layer_type, str) or not isinstance(config, dict):
            raise ModelArchiveError("invalid layer entry")
        prefix = f"layers[{index}]"
        try:
            if layer_type == "Dense":
                in_features = int(config["in_features"])
                out_features = int(config["out_features"])
                if in_features < 1 or out_features < 1:
                    raise ValueError
                shapes[f"{prefix}.weight"] = [in_features, out_features]
                if bool(config.get("bias", True)):
                    shapes[f"{prefix}.bias"] = [out_features]
            elif layer_type == "Embedding":
                num_embeddings = int(config["num_embeddings"])
                embedding_dim = int(config["embedding_dim"])
                if num_embeddings < 1 or embedding_dim < 1:
                    raise ValueError
                shapes[f"{prefix}.weight"] = [num_embeddings, embedding_dim]
            elif layer_type == "LayerNorm":
                normalized_shape = int(config["normalized_shape"])
                if normalized_shape < 1:
                    raise ValueError
                shapes[f"{prefix}.weight"] = [normalized_shape]
                shapes[f"{prefix}.bias"] = [normalized_shape]
            elif layer_type == "Dropout" or layer_type in _ACTIVATIONS:
                pass
            else:
                raise ModelArchiveError(f"unsupported layer operation: {layer_type!r}")
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelArchiveError(f"invalid {layer_type} configuration") from exc
    return shapes


def _validate_architecture(architecture: list[Any], expected: dict[str, Any]) -> None:
    """Reject architectures that disagree with the declared parameter table.

    This runs before layers are constructed so an untrusted architecture cannot
    trigger a large allocation that the manifest never declared.
    """

    if not isinstance(expected, dict):
        raise ModelArchiveError("parameter table must be a JSON object")
    shapes = _architecture_shapes(architecture)
    if set(shapes) != set(expected):
        missing = sorted(set(shapes) - set(expected))
        extra = sorted(set(expected) - set(shapes))
        raise ModelArchiveError(
            f"architecture parameter table mismatch (missing={missing}, unexpected={extra})"
        )
    for name, shape in shapes.items():
        record = expected[name]
        if not isinstance(record, dict):
            raise ModelArchiveError(f"invalid parameter record for {name!r}")
        try:
            declared = [int(dimension) for dimension in record.get("shape", [])]
        except (TypeError, ValueError) as exc:
            raise ModelArchiveError(f"invalid shape for parameter {name!r}") from exc
        if declared != shape:
            raise ModelArchiveError(f"architecture shape mismatch for parameter {name!r}")


def _load_arrays(
    arrays_bytes: bytes,
    expected: dict[str, Any],
    max_decompressed_bytes: int,
) -> dict[str, np.ndarray]:
    validate_npz_payload(
        arrays_bytes,
        expected,
        max_decompressed_bytes,
        kind="model archive",
    )
    try:
        with np.load(io.BytesIO(arrays_bytes), allow_pickle=False) as arrays:
            state = {name: arrays[name] for name in arrays.files}
    except (ValueError, OSError) as exc:
        raise ModelArchiveError(f"array data is unreadable: {exc}") from exc
    for array in state.values():
        if array.dtype.hasobject:
            raise ModelArchiveError("object arrays are not allowed")
    if not isinstance(expected, dict):
        raise ModelArchiveError("parameter table must be a JSON object")
    if set(state) != set(expected):
        missing = sorted(set(expected) - set(state))
        extra = sorted(set(state) - set(expected))
        raise ModelArchiveError(f"parameter table mismatch (missing={missing}, unexpected={extra})")
    for name, array in state.items():
        if not np.issubdtype(array.dtype, np.floating):
            raise ModelArchiveError(
                f"unsupported dtype {array.dtype} for parameter {name!r}; only floating dtypes are allowed"
            )
        record = expected[name]
        if not isinstance(record, dict):
            raise ModelArchiveError(f"invalid parameter record for {name!r}")
        if list(array.shape) != [int(dim) for dim in record.get("shape", [])]:
            raise ModelArchiveError(f"shape mismatch for parameter {name!r}")
        if str(array.dtype) != str(record.get("dtype")):
            raise ModelArchiveError(f"dtype mismatch for parameter {name!r}")
    return state


def load_model(
    path: str | Path,
    max_archive_bytes: int = 100_000_000,
    max_entries: int = 100,
    max_decompressed_bytes: int = 1_000_000_000,
) -> Sequential:
    """Load a model archive with path, size, schema, shape and checksum checks.

    ``max_decompressed_bytes`` bounds the total uncompressed size of the inner
    ``arrays.npz`` payload. It is checked from the ZIP directory before NumPy
    materialises any array.
    """

    payload = _read_archive(Path(path), max_archive_bytes, max_entries)
    manifest = payload["manifest"]
    expected = manifest.get("parameters", {})
    _validate_architecture(payload["architecture"], expected)
    state = _load_arrays(payload["arrays_bytes"], expected, max_decompressed_bytes)
    layers = [_build_layer(entry) for entry in payload["architecture"]]
    model = Sequential(layers)
    try:
        model.load_state_dict(state)
    except (KeyError, ValueError, TypeError) as exc:
        raise ModelArchiveError(f"parameter validation failed: {exc}") from exc
    model.archive_manifest = dict(manifest)
    model.archive_metadata = dict(manifest.get("metadata", {}))
    model.archive_preprocessing = dict(manifest.get("preprocessing", {}))
    model.archive_class_labels = manifest.get("class_labels")
    return model
