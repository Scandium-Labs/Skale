"""Validation for nested NPZ payloads inside untrusted archive containers.

``numpy.load`` reads a ZIP archive and allocates every array it finds. A small
compressed ``.npz`` can therefore request gigabytes of memory even when the
outer archive is small. These helpers inspect the ZIP directory and each
``.npy`` header *before* any array data is materialised, rejecting entries that
do not match the declared parameter table or exceed a decompression budget.
"""

from __future__ import annotations

import ast
import io
import zipfile
from typing import Any

import numpy as np

from ..exceptions import ModelArchiveError

__all__ = ["validate_npz_payload", "validate_element_budget"]

_MAX_INNER_ENTRIES = 10_000
# Real ``.npy`` headers are under a few hundred bytes. A large cap allows
# unusual shape descriptors without letting an attacker request huge reads.
_MAX_NPY_HEADER_BYTES = 64 * 1024
_NPY_MAGIC = b"\x93NUMPY"


def _declared_array(record: Any, name: str) -> tuple[tuple[int, ...], np.dtype]:
    if not isinstance(record, dict):
        raise ModelArchiveError(f"invalid parameter record for {name!r}")
    shape = record.get("shape")
    dtype = record.get("dtype")
    if not isinstance(shape, (list, tuple)):
        raise ModelArchiveError(f"invalid shape for parameter {name!r}")
    try:
        dimensions = tuple(int(dimension) for dimension in shape)
    except (TypeError, ValueError) as exc:
        raise ModelArchiveError(f"invalid shape for parameter {name!r}") from exc
    if any(dimension < 0 for dimension in dimensions):
        raise ModelArchiveError(f"invalid shape for parameter {name!r}")
    try:
        dtype_object = np.dtype(dtype)
    except (TypeError, ValueError) as exc:
        raise ModelArchiveError(f"invalid dtype for parameter {name!r}") from exc
    if dtype_object.hasobject:
        raise ModelArchiveError(f"object dtype is not allowed for parameter {name!r}")
    return dimensions, dtype_object


def _read_npy_header(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
) -> tuple[tuple[int, ...], np.dtype, int]:
    """Read and parse a ``.npy`` header without decompressing array data.

    Returns the declared shape, dtype and total header length in bytes.
    """

    with archive.open(info) as handle:
        preamble = handle.read(8)
        if len(preamble) != 8 or preamble[:6] != _NPY_MAGIC:
            raise ModelArchiveError(f"{info.filename!r} is not a valid .npy entry")
        major = preamble[6]
        if major == 1:
            length_bytes = handle.read(2)
        elif major in {2, 3}:
            length_bytes = handle.read(4)
        else:
            raise ModelArchiveError(f"{info.filename!r} uses an unsupported .npy version")
        if len(length_bytes) not in {2, 4}:
            raise ModelArchiveError(f"{info.filename!r} has a truncated .npy header")
        header_length = int.from_bytes(length_bytes, "little")
        if not 1 <= header_length <= _MAX_NPY_HEADER_BYTES:
            raise ModelArchiveError(f"{info.filename!r} has an invalid .npy header length")
        header = handle.read(header_length)
        if len(header) != header_length:
            raise ModelArchiveError(f"{info.filename!r} has a truncated .npy header")

    encoding = "utf-8" if major == 3 else "latin1"
    try:
        metadata = ast.literal_eval(header.decode(encoding))
    except (UnicodeDecodeError, ValueError, SyntaxError) as exc:
        raise ModelArchiveError(f"{info.filename!r} has an unreadable .npy header") from exc
    if not isinstance(metadata, dict):
        raise ModelArchiveError(f"{info.filename!r} has an invalid .npy header")
    shape = metadata.get("shape")
    descriptor = metadata.get("descr")
    if not isinstance(shape, tuple) or not all(
        isinstance(dimension, int) and not isinstance(dimension, bool) and dimension >= 0
        for dimension in shape
    ):
        raise ModelArchiveError(f"{info.filename!r} has an invalid .npy shape")
    if not isinstance(metadata.get("fortran_order"), bool):
        raise ModelArchiveError(f"{info.filename!r} has an invalid .npy order flag")
    try:
        dtype = np.dtype(descriptor)
    except (TypeError, ValueError) as exc:
        raise ModelArchiveError(f"{info.filename!r} has an invalid .npy dtype") from exc
    if dtype.hasobject:
        raise ModelArchiveError(f"{info.filename!r} uses object dtype")
    header_bytes = 8 + len(length_bytes) + header_length
    return shape, dtype, header_bytes


def validate_npz_payload(
    payload: bytes,
    expected: dict[str, Any],
    max_decompressed_bytes: int,
    *,
    kind: str = "archive",
) -> None:
    """Check an inner ``.npz`` payload without decompressing its arrays.

    The declared parameter table is authoritative: every inner entry must map
    to a record, the ``.npy`` header must declare exactly that shape and dtype,
    the data size must match, and the sum of uncompressed entry sizes must stay
    within ``max_decompressed_bytes``.
    """

    if max_decompressed_bytes < 1:
        raise ValueError("max_decompressed_bytes must be positive")
    if not isinstance(expected, dict):
        raise ModelArchiveError(f"{kind} parameter table must be a JSON object")
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise ModelArchiveError(f"{kind} array data is not a valid NPZ archive") from exc
    with archive:
        infos = archive.infolist()
        if len(infos) > _MAX_INNER_ENTRIES:
            raise ModelArchiveError(f"{kind} array data contains too many entries")
        names = [info.filename for info in infos]
        if len(set(names)) != len(names):
            raise ModelArchiveError(f"{kind} array data contains duplicate entries")
        expected_names = {f"{name}.npy" for name in expected}
        if set(names) != expected_names:
            missing = sorted(expected_names - set(names))
            unexpected = sorted(set(names) - expected_names)
            raise ModelArchiveError(
                f"{kind} parameter table mismatch (missing={missing}, unexpected={unexpected})"
            )
        declared = {name: _declared_array(record, name) for name, record in expected.items()}
        total_bytes = 0
        for info in infos:
            if info.is_dir():
                raise ModelArchiveError(f"{kind} array data contains a directory entry")
            if info.flag_bits & 0x1:
                raise ModelArchiveError(f"{kind} array data contains an encrypted entry")
            name = info.filename.removesuffix(".npy")
            shape, dtype = declared[name]
            header_shape, header_dtype, header_bytes = _read_npy_header(archive, info)
            if header_shape != shape:
                raise ModelArchiveError(
                    f"shape mismatch for array {name!r}: header declares "
                    f"{header_shape}, manifest declares {shape}"
                )
            if header_dtype != dtype:
                raise ModelArchiveError(
                    f"dtype mismatch for array {name!r}: header declares "
                    f"{header_dtype}, manifest declares {dtype}"
                )
            expected_bytes = int(np.prod(shape, dtype=object)) * dtype.itemsize
            data_bytes = info.file_size - header_bytes
            if data_bytes != expected_bytes:
                raise ModelArchiveError(
                    f"size mismatch for array {name!r}: {data_bytes} data bytes, "
                    f"declared shape requires {expected_bytes}"
                )
            if expected_bytes > max_decompressed_bytes:
                raise ModelArchiveError(f"array {name!r} exceeds the decompressed-size limit")
            total_bytes += info.file_size
            if total_bytes > max_decompressed_bytes:
                raise ModelArchiveError("decompressed arrays exceed the configured limit")


def validate_element_budget(
    expected: dict[str, Any],
    max_elements: int,
    *,
    kind: str = "archive",
) -> None:
    """Reject a manifest that declares more parameter elements than allowed."""

    if max_elements < 1:
        raise ValueError("max_elements must be positive")
    if not isinstance(expected, dict):
        raise ModelArchiveError(f"{kind} parameter table must be a JSON object")
    total = 0
    for name, record in expected.items():
        shape, _ = _declared_array(record, name)
        total += int(np.prod(shape, dtype=object))
        if total > max_elements:
            raise ModelArchiveError(
                f"{kind} exceeds the maximum parameter count ({max_elements} elements)"
            )
