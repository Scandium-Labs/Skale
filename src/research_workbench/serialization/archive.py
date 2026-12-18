"""Safe, versioned, data-only model archives.

Only a deliberately supported subset of ``Sequential`` layers is serializable in
this release. Archives contain JSON metadata and NumPy arrays, never pickled
objects or imported class names.

Layout of a ``.rwmodel`` file (a ZIP container)::

    manifest.json          schema version, provenance, parameter table
    architecture.json      ordered layer types and configuration
    arrays.npz             parameter arrays (``allow_pickle=False``)
    checksums.json         SHA-256 of the manifest, architecture and arrays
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
from ._io import atomic_zip_write, json_bytes, loads_json, sha256_hex
from ._npz import validate_element_budget, validate_npz_payload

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


def _build_layer_checked(entry: dict[str, Any]):
    try:
        return _build_layer(entry)
    except ModelArchiveError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ModelArchiveError(f"invalid layer configuration: {exc!r}") from exc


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
    entries = {
        "manifest.json": json_bytes("manifest.json", manifest),
        "architecture.json": json_bytes("architecture.json", architecture),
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
        raise ModelArchiveError(f"archive not found: {path}")
    if path.stat().st_size > max_archive_bytes:
        raise ModelArchiveError("archive exceeds the maximum size")
    if expected_sha256 is not None:
        actual = sha256_hex(path.read_bytes())
        if actual != expected_sha256.lower():
            raise ModelArchiveError("file SHA-256 mismatch")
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
        raw = {name: archive.read(name) for name in _ALLOWED_ENTRIES}
    checksums = loads_json("checksums.json", raw["checksums.json"])
    if not isinstance(checksums, dict):
        raise ModelArchiveError("checksums must be a JSON object")
    if not isinstance(checksums.get("arrays.npz"), str):
        raise ModelArchiveError("checksums must include arrays.npz")
    for name in ("manifest.json", "architecture.json", "arrays.npz"):
        expected = checksums.get(name)
        if expected is None:
            continue
        if not isinstance(expected, str) or sha256_hex(raw[name]) != expected:
            raise ModelArchiveError(f"checksum mismatch for {name}")
    manifest = loads_json("manifest.json", raw["manifest.json"])
    architecture = loads_json("architecture.json", raw["architecture.json"])
    arrays_bytes = raw["arrays.npz"]
    if not isinstance(manifest, dict):
        raise ModelArchiveError("manifest must be a JSON object")
    if manifest.get("schema_version") != ARCHIVE_SCHEMA_VERSION:
        raise ModelArchiveError(f"unsupported archive version: {manifest.get('schema_version')}")
    if manifest.get("model_type") != "Sequential":
        raise ModelArchiveError(f"unsupported model type: {manifest.get('model_type')!r}")
    if not isinstance(architecture, list) or not architecture:
        raise ModelArchiveError("architecture must be a non-empty list")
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
    max_elements: int = 100_000_000,
    expected_sha256: str | None = None,
) -> Sequential:
    """Load a model archive with path, size, schema, shape and checksum checks.

    ``max_decompressed_bytes`` bounds the total uncompressed size of the inner
    ``arrays.npz`` payload. ``max_elements`` bounds the total parameter element
    count implied by the manifest and architecture before any layer is built.
    ``expected_sha256`` optionally pins the complete file digest obtained from a
    trusted channel; embedded checksums detect corruption, not tampering.
    """

    payload = _read_archive(
        Path(path),
        max_archive_bytes,
        max_entries,
        expected_sha256=expected_sha256,
    )
    manifest = payload["manifest"]
    expected = manifest.get("parameters", {})
    _validate_architecture(payload["architecture"], expected)
    validate_element_budget(expected, max_elements, kind="model archive")
    state = _load_arrays(payload["arrays_bytes"], expected, max_decompressed_bytes)
    layers = [_build_layer_checked(entry) for entry in payload["architecture"]]
    model = Sequential(layers)
    try:
        model.load_state_dict(state)
    except (KeyError, ValueError, TypeError) as exc:
        raise ModelArchiveError(f"parameter validation failed: {exc}") from exc
    metadata = manifest.get("metadata", {})
    preprocessing = manifest.get("preprocessing", {})
    class_labels = manifest.get("class_labels")
    if not isinstance(metadata, dict):
        raise ModelArchiveError("manifest metadata must be a JSON object")
    if not isinstance(preprocessing, dict):
        raise ModelArchiveError("manifest preprocessing must be a JSON object")
    if class_labels is not None and not isinstance(class_labels, list):
        raise ModelArchiveError("manifest class_labels must be a list or null")
    model.archive_manifest = dict(manifest)
    model.archive_metadata = dict(metadata)
    model.archive_preprocessing = dict(preprocessing)
    model.archive_class_labels = class_labels
    return model
