"""Safe model archive tests (1.11.0)."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest

from research_workbench.exceptions import ModelArchiveError
from research_workbench.neural_networks import (
    Adam,
    Dense,
    Dropout,
    Embedding,
    LayerNorm,
    ReLU,
    Sequential,
    Tensor,
)
from research_workbench.serialization import (
    load_checkpoint,
    load_model,
    save_checkpoint,
    save_model,
)


def make_model() -> Sequential:
    return Sequential([Dense(2, 4, seed=0), ReLU(), Dense(4, 1, seed=1)])


def rewrite_archive(
    source: Path,
    destination: Path,
    replacements: dict[str, bytes],
    extra: dict[str, bytes] | None = None,
):
    with zipfile.ZipFile(source) as reader:
        entries = {name: reader.read(name) for name in reader.namelist()}
    entries.update(replacements)
    entries.update(extra or {})
    if "checksums.json" in entries and "checksums.json" not in replacements:
        entries["checksums.json"] = json.dumps(
            {
                name: hashlib.sha256(data).hexdigest()
                for name, data in entries.items()
                if name != "checksums.json"
                and name
                in {
                    "manifest.json",
                    "architecture.json",
                    "arrays.npz",
                }
            },
            indent=2,
            sort_keys=True,
        ).encode()
    with zipfile.ZipFile(destination, "w") as writer:
        for name, data in entries.items():
            writer.writestr(name, data)


def test_roundtrip_predictions_and_metadata(tmp_path):
    model = make_model()
    inputs = np.random.default_rng(0).normal(size=(4, 2))
    before = model.predict(inputs)
    path = save_model(model, tmp_path / "model.rwmodel", metadata={"experiment": "exp_1"})
    loaded = load_model(path)
    assert np.allclose(before, loaded.predict(inputs))
    assert loaded.archive_metadata["experiment"] == "exp_1"
    assert loaded.archive_manifest["schema_version"] == 1


def test_supported_layer_types_roundtrip(tmp_path):
    model = Sequential(
        [
            Dense(4, 4, seed=0),
            LayerNorm(4),
            ReLU(),
            Dropout(0.1),
            Dense(4, 2, seed=1),
        ]
    )
    loaded = load_model(save_model(model, tmp_path / "layers.rwmodel"))
    assert [type(layer).__name__ for layer in loaded.layers] == [
        "Dense",
        "LayerNorm",
        "ReLU",
        "Dropout",
        "Dense",
    ]
    for name, parameter in model.named_parameters():
        assert np.array_equal(parameter.data, dict(loaded.named_parameters())[name].data)

    embedding = Sequential([Embedding(10, 3), Dense(3, 1, seed=2)])
    loaded_embedding = load_model(save_model(embedding, tmp_path / "embedding.rwmodel"))
    assert np.array_equal(
        embedding.layers[0].weight.data,
        loaded_embedding.layers[0].weight.data,
    )


def test_fresh_process_roundtrip(tmp_path):
    model = make_model()
    inputs = np.random.default_rng(1).normal(size=(3, 2))
    expected = model.predict(inputs)
    path = save_model(model, tmp_path / "fresh.rwmodel")
    np.save(tmp_path / "inputs.npy", inputs)
    code = """
import sys, numpy as np
from research_workbench.serialization import load_model
model = load_model(sys.argv[1])
inputs = np.load(sys.argv[2])
print(model.predict(inputs).ravel().tolist())
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(path), str(tmp_path / "inputs.npy")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert np.allclose(json.loads(result.stdout), expected.ravel())


def test_checksum_failure(tmp_path):
    model = make_model()
    source = save_model(model, tmp_path / "source.rwmodel")
    with zipfile.ZipFile(source) as archive:
        checksums = json.loads(archive.read("checksums.json"))
    checksums["arrays.npz"] = "broken"
    corrupt = tmp_path / "corrupt.rwmodel"
    rewrite_archive(source, corrupt, {"checksums.json": json.dumps(checksums).encode()})
    with pytest.raises(ModelArchiveError, match="checksum"):
        load_model(corrupt)


def test_unsupported_schema_version(tmp_path):
    source = save_model(make_model(), tmp_path / "source.rwmodel")
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    manifest["schema_version"] = 99
    changed = tmp_path / "version.rwmodel"
    rewrite_archive(source, changed, {"manifest.json": json.dumps(manifest).encode()})
    with pytest.raises(ModelArchiveError, match="unsupported archive version"):
        load_model(changed)


def test_unknown_layer_and_missing_entry(tmp_path):
    source = save_model(make_model(), tmp_path / "source.rwmodel")
    with zipfile.ZipFile(source) as archive:
        architecture = json.loads(archive.read("architecture.json"))
    architecture.append({"type": "Conv2D", "config": {}})
    unknown = tmp_path / "unknown.rwmodel"
    rewrite_archive(source, unknown, {"architecture.json": json.dumps(architecture).encode()})
    with pytest.raises(ModelArchiveError, match="unsupported layer"):
        load_model(unknown)

    missing = tmp_path / "missing.rwmodel"
    with zipfile.ZipFile(source) as reader, zipfile.ZipFile(missing, "w") as writer:
        for name in reader.namelist():
            if name != "architecture.json":
                writer.writestr(name, reader.read(name))
    with pytest.raises(ModelArchiveError, match="missing required"):
        load_model(missing)


def test_path_traversal_and_size_limits(tmp_path):
    source = save_model(make_model(), tmp_path / "source.rwmodel")
    traversal = tmp_path / "traversal.rwmodel"
    rewrite_archive(source, traversal, {}, extra={"../evil.txt": b"bad"})
    with pytest.raises(ModelArchiveError):
        load_model(traversal)
    with pytest.raises(ModelArchiveError, match="maximum size"):
        load_model(source, max_archive_bytes=10)


def _crafted_npz_archive(
    source: Path,
    destination: Path,
    manifest_field: str,
    prefix: str,
    large_key: str,
    large_length: int,
) -> Path:
    """Replace the inner arrays with a large entry that the manifest does not declare."""

    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        manifest = json.loads(archive.read("manifest.json"))
        contents = {name: archive.read(name) for name in names if name != "arrays.npz"}
    table = manifest[manifest_field]
    arrays = {f"{prefix}{name}": np.zeros(1) for name in table}
    arrays[large_key] = np.zeros(large_length)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    arrays_bytes = buffer.getvalue()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            if name == "checksums.json":
                data = json.dumps({"arrays.npz": hashlib.sha256(arrays_bytes).hexdigest()}).encode()
            archive.writestr(name, data)
        archive.writestr("arrays.npz", arrays_bytes)
    return destination


def test_inner_npz_bomb_rejected_without_large_allocation(tmp_path):
    import tracemalloc

    source = save_model(make_model(), tmp_path / "source.rwmodel")
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        parameter = sorted(manifest["parameters"])[0]
    bomb = _crafted_npz_archive(
        source,
        tmp_path / "bomb.rwmodel",
        "parameters",
        "",
        parameter,
        5_000_000,
    )
    tracemalloc.start()
    try:
        with pytest.raises(ModelArchiveError, match="shape mismatch"):
            load_model(bomb)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 8 * 1024 * 1024, f"loader allocated {peak / 1024 / 1024:.1f} MB"


def test_decompressed_size_budget(tmp_path):
    source = save_model(make_model(), tmp_path / "source.rwmodel")
    with pytest.raises(ModelArchiveError, match="decompressed"):
        load_model(source, max_decompressed_bytes=10)


def _forged_npy_header(shape: tuple[int, ...], dtype: str = "<f8") -> bytes:
    """Build a header that declares an array larger than its (absent) data."""

    text = f"{{'descr': {dtype!r}, 'fortran_order': False, 'shape': {shape!r}, }}"
    padding = (-(10 + len(text) + 1)) % 64
    text = text + " " * padding + "\n"
    return b"\x93NUMPY\x01\x00" + len(text).to_bytes(2, "little") + text.encode("latin1")


def test_inner_npy_header_bomb_rejected_without_allocation(tmp_path):
    import tracemalloc

    source = save_model(make_model(), tmp_path / "source.rwmodel")
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        contents = {name: archive.read(name) for name in archive.namelist()}
    parameter = sorted(manifest["parameters"])[0]
    with zipfile.ZipFile(io.BytesIO(contents["arrays.npz"])) as inner:
        entries = {info.filename: inner.read(info) for info in inner.infolist()}
    entries[f"{parameter}.npy"] = _forged_npy_header((5_000_000,))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as inner:
        for name, data in entries.items():
            inner.writestr(name, data)
    arrays_bytes = buffer.getvalue()
    contents["arrays.npz"] = arrays_bytes
    contents["checksums.json"] = json.dumps(
        {"arrays.npz": hashlib.sha256(arrays_bytes).hexdigest()}
    ).encode()
    forged = tmp_path / "header-bomb.rwmodel"
    with zipfile.ZipFile(forged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    tracemalloc.start()
    try:
        with pytest.raises(ModelArchiveError, match="shape mismatch"):
            load_model(forged)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 8 * 1024 * 1024, f"loader allocated {peak / 1024 / 1024:.1f} MB"


def test_checkpoint_inner_npz_bomb_rejected_without_large_allocation(tmp_path):
    import tracemalloc

    source = save_checkpoint(tmp_path / "source.rwcheckpoint", make_model())
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        parameter = sorted(manifest["model_parameters"])[0]
    bomb = _crafted_npz_archive(
        source,
        tmp_path / "bomb.rwcheckpoint",
        "model_parameters",
        "model::",
        f"model::{parameter}",
        5_000_000,
    )
    tracemalloc.start()
    try:
        with pytest.raises(ModelArchiveError, match="shape mismatch"):
            load_checkpoint(bomb)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 8 * 1024 * 1024, f"loader allocated {peak / 1024 / 1024:.1f} MB"


def test_checkpoint_rejects_unexpected_optimizer_state_keys(tmp_path):
    model = make_model()
    optimizer = Adam(model.parameters(), learning_rate=0.01)
    source = save_checkpoint(tmp_path / "optimizer.rwcheckpoint", model, optimizer)
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    manifest["optimizer_state"]["learning_rate"] = {"kind": "scalar", "value": 0.5}
    manifest["optimizer_state"]["step"] = {"kind": "scalar", "value": None}
    tampered = tmp_path / "tampered.rwcheckpoint"
    rewrite_archive(
        source,
        tampered,
        {"manifest.json": json.dumps(manifest).encode()},
    )
    target_optimizer = Adam(make_model().parameters(), learning_rate=0.01)
    with pytest.raises(ModelArchiveError, match="unexpected optimizer state"):
        load_checkpoint(tampered, optimizer=target_optimizer)
    assert target_optimizer.learning_rate == pytest.approx(0.01)
    assert callable(target_optimizer.step)


def test_checkpoint_optimizer_roundtrip_still_works(tmp_path):
    model = make_model()
    optimizer = Adam(model.parameters(), learning_rate=0.01)
    for parameter in model.parameters():
        parameter.grad = np.ones_like(parameter.data)
    optimizer.step()
    path = save_checkpoint(tmp_path / "resume.rwcheckpoint", model, optimizer)
    restored_model = make_model()
    restored_optimizer = Adam(restored_model.parameters(), learning_rate=0.01)
    load_checkpoint(path, model=restored_model, optimizer=restored_optimizer)
    assert restored_optimizer.t == optimizer.t
    assert np.allclose(restored_optimizer.first[0], optimizer.first[0])
    assert np.allclose(restored_optimizer.first[1], optimizer.first[1])


def test_initializer_error_is_wrapped_and_checkpoint_json_errors(tmp_path):
    source = save_model(Sequential([Dense(2, 4)]), tmp_path / "initializer-src.rwmodel")
    with zipfile.ZipFile(source) as archive:
        architecture = json.loads(archive.read("architecture.json"))
    architecture[0]["config"]["initializer"] = "nope"
    changed = tmp_path / "initializer.rwmodel"
    rewrite_archive(
        source,
        changed,
        {"architecture.json": json.dumps(architecture).encode()},
    )
    with pytest.raises(ModelArchiveError, match="invalid layer configuration"):
        load_model(changed)

    checkpoint = save_checkpoint(tmp_path / "checkpoint.rwcheckpoint", make_model())
    broken = tmp_path / "broken.rwcheckpoint"
    rewrite_archive(checkpoint, broken, {"manifest.json": b"{not json"})
    with pytest.raises(ModelArchiveError, match="not valid JSON"):
        load_checkpoint(broken)


def test_unsupported_model_family(tmp_path):
    with pytest.raises(ModelArchiveError):
        save_model(object(), tmp_path / "bad.rwmodel")


def test_parameter_dtype_and_shape_tables(tmp_path):
    source = save_model(make_model(), tmp_path / "source.rwmodel")
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    name = sorted(manifest["parameters"])[0]
    manifest["parameters"][name]["dtype"] = "float32"
    tampered = tmp_path / "dtype.rwmodel"
    rewrite_archive(source, tampered, {"manifest.json": json.dumps(manifest).encode()})
    with pytest.raises(ModelArchiveError, match="dtype mismatch"):
        load_model(tampered)

    manifest["parameters"][name]["dtype"] = "float64"
    manifest["parameters"][name]["shape"] = [999]
    tampered = tmp_path / "shape.rwmodel"
    rewrite_archive(source, tampered, {"manifest.json": json.dumps(manifest).encode()})
    with pytest.raises(ModelArchiveError, match="shape mismatch"):
        load_model(tampered)


def test_duplicate_archive_entries_rejected(tmp_path):
    source = save_model(make_model(), tmp_path / "source.rwmodel")
    duplicate = tmp_path / "duplicate.rwmodel"
    with zipfile.ZipFile(source) as reader, zipfile.ZipFile(duplicate, "w") as writer:
        for name in reader.namelist():
            writer.writestr(name, reader.read(name))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            writer.writestr("manifest.json", reader.read("manifest.json"))
    with pytest.raises(ModelArchiveError, match="duplicate entries"):
        load_model(duplicate)


def train_step(model: Sequential) -> Adam:
    optimizer = Adam(model.parameters(), 0.01)
    inputs = np.random.default_rng(2).normal(size=(8, 2))
    output = model(Tensor(inputs))
    (output * output).mean().backward()
    optimizer.step()
    return optimizer


def test_checkpoint_resume_roundtrip(tmp_path):
    model = make_model()
    optimizer = train_step(model)
    inputs = np.random.default_rng(3).normal(size=(5, 2))
    expected = model.predict(inputs)
    path = save_checkpoint(tmp_path / "state.rwcheckpoint", model, optimizer, metadata={"epoch": 4})
    restored = make_model()
    restored_optimizer = Adam(restored.parameters(), 0.01)
    checkpoint = load_checkpoint(path, model=restored, optimizer=restored_optimizer)
    assert np.allclose(expected, restored.predict(inputs))
    assert checkpoint.metadata["epoch"] == 4
    assert checkpoint.optimizer_state is not None
    assert restored_optimizer.t == optimizer.t


def test_checkpoint_fresh_process(tmp_path):
    model = make_model()
    optimizer = train_step(model)
    inputs = np.random.default_rng(4).normal(size=(3, 2))
    expected = model.predict(inputs)
    path = save_checkpoint(tmp_path / "fresh.rwcheckpoint", model, optimizer)
    np.save(tmp_path / "inputs.npy", inputs)
    code = """
import sys, numpy as np
from research_workbench.neural_networks import Adam, Dense, ReLU, Sequential
from research_workbench.serialization import load_checkpoint
model = Sequential([Dense(2, 4), ReLU(), Dense(4, 1)])
optimizer = Adam(model.parameters(), 0.01)
load_checkpoint(sys.argv[1], model=model, optimizer=optimizer)
print(model.predict(np.load(sys.argv[2])).ravel().tolist())
print(optimizer.t)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(path), str(tmp_path / "inputs.npy")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert np.allclose(json.loads(lines[0]), expected.ravel())
    assert int(lines[1]) == optimizer.t


def test_checkpoint_negative_cases(tmp_path):
    source = save_checkpoint(tmp_path / "source.rwcheckpoint", make_model())
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    manifest["schema_version"] = 99
    changed = tmp_path / "version.rwcheckpoint"
    rewrite_archive(source, changed, {"manifest.json": json.dumps(manifest).encode()})
    with pytest.raises(ModelArchiveError, match="unsupported checkpoint version"):
        load_checkpoint(changed)

    with zipfile.ZipFile(source) as archive:
        checksums = json.loads(archive.read("checksums.json"))
    checksums["arrays.npz"] = "broken"
    corrupt = tmp_path / "corrupt.rwcheckpoint"
    rewrite_archive(source, corrupt, {"checksums.json": json.dumps(checksums).encode()})
    with pytest.raises(ModelArchiveError, match="checksum"):
        load_checkpoint(corrupt)

    with pytest.raises(ModelArchiveError, match="not found"):
        load_checkpoint(tmp_path / "missing.rwcheckpoint")


def test_non_floating_parameter_dtype_rejected(tmp_path):
    source = save_model(make_model(), tmp_path / "source.rwmodel")
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        architecture_bytes = archive.read("architecture.json")
        with np.load(io.BytesIO(archive.read("arrays.npz")), allow_pickle=False) as arrays:
            state = {name: arrays[name].copy() for name in arrays.files}
    name = sorted(state)[0]
    state[name] = state[name].astype(np.complex128)
    manifest["parameters"][name]["dtype"] = "complex128"
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **state)
    arrays_bytes = buffer.getvalue()
    checksums = {"arrays.npz": hashlib.sha256(arrays_bytes).hexdigest()}
    tampered = tmp_path / "complex.rwmodel"
    with zipfile.ZipFile(tampered, "w") as writer:
        writer.writestr("manifest.json", json.dumps(manifest))
        writer.writestr("architecture.json", architecture_bytes)
        writer.writestr("checksums.json", json.dumps(checksums))
        writer.writestr("arrays.npz", arrays_bytes)
    with pytest.raises(ModelArchiveError, match="unsupported dtype"):
        load_model(tampered)


def _custom_archive(
    tmp_path: Path, manifest: dict, architecture: list, arrays_bytes: bytes
) -> Path:
    path = tmp_path / "custom.rwmodel"
    entries = {
        "manifest.json": json.dumps(manifest, sort_keys=True).encode(),
        "architecture.json": json.dumps(architecture, sort_keys=True).encode(),
        "arrays.npz": arrays_bytes,
    }
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in entries.items()}
    entries["checksums.json"] = json.dumps(checksums, sort_keys=True).encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return path


def test_malformed_archives_raise_model_archive_error(tmp_path):
    source = save_model(make_model(), tmp_path / "source.rwmodel")
    bad_json = tmp_path / "badjson.rwmodel"
    rewrite_archive(source, bad_json, {"manifest.json": b"{not json"})
    with pytest.raises(ModelArchiveError, match="not valid JSON"):
        load_model(bad_json)

    non_finite = tmp_path / "nonfinite.rwmodel"
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    raw = json.dumps(manifest).replace('"schema_version": 1', '"schema_version": NaN')
    rewrite_archive(source, non_finite, {"manifest.json": raw.encode()})
    with pytest.raises(ModelArchiveError, match="not valid JSON"):
        load_model(non_finite)

    for index, config in enumerate(
        [
            {"out_features": 3},
            {"in_features": "abc", "out_features": 3},
            {"in_features": [1], "out_features": 3},
            {"in_features": 2, "out_features": 4, "bias": True, "initializer": "nope"},
        ]
    ):
        architecture = [{"type": "Dense", "config": config}]
        changed = tmp_path / f"bad-{index}.rwmodel"
        rewrite_archive(
            source,
            changed,
            {"architecture.json": json.dumps(architecture).encode()},
        )
        with pytest.raises(ModelArchiveError):
            load_model(changed)

    dropout = tmp_path / "dropout.rwmodel"
    architecture = [{"type": "Dropout", "config": {"p": 7.0}}]
    architecture_source = save_model(Sequential([Dropout(0.1)]), tmp_path / "dropout-src.rwmodel")
    rewrite_archive(
        architecture_source,
        dropout,
        {"architecture.json": json.dumps(architecture).encode()},
    )
    with pytest.raises(ModelArchiveError):
        load_model(dropout)


def test_huge_architecture_is_rejected_before_allocation(tmp_path):
    manifest = {
        "schema_version": 1,
        "model_type": "Sequential",
        "package_version": "1.1.3",
        "created_at": "2026-12-12T00:00:00+00:00",
        "metadata": {},
        "preprocessing": {},
        "class_labels": None,
        "parameters": {
            "layers[0].weight": {"shape": [50_000, 50_000], "dtype": "float64"},
            "layers[0].bias": {"shape": [50_000], "dtype": "float64"},
        },
    }
    architecture = [
        {
            "type": "Dense",
            "config": {"in_features": 50_000, "out_features": 50_000, "bias": True},
        }
    ]
    buffer = io.BytesIO()
    np.savez_compressed(buffer)
    path = _custom_archive(tmp_path, manifest, architecture, buffer.getvalue())
    with pytest.raises(ModelArchiveError, match="maximum parameter count"):
        load_model(path)
    with pytest.raises(ModelArchiveError, match="maximum parameter count"):
        load_model(path, max_elements=10)


def test_failed_save_preserves_existing_archives(tmp_path):
    model_path = save_model(make_model(), tmp_path / "model.rwmodel")
    before = model_path.read_bytes()
    with pytest.raises(ModelArchiveError, match="serialis"):
        save_model(make_model(), model_path, metadata={"bad": object()})
    assert model_path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))

    checkpoint_path = save_checkpoint(tmp_path / "state.rwcheckpoint", make_model())
    before_checkpoint = checkpoint_path.read_bytes()
    with pytest.raises(ModelArchiveError, match="serialis"):
        save_checkpoint(
            checkpoint_path,
            make_model(),
            metadata={"bad": object()},
        )
    assert checkpoint_path.read_bytes() == before_checkpoint
    assert not list(tmp_path.glob("*.tmp"))


def test_manifest_tampering_and_expected_sha256(tmp_path):
    source = save_model(make_model(), tmp_path / "source.rwmodel")
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        original_checksums = archive.read("checksums.json")
    manifest["metadata"] = {"tampered": True}
    tampered = tmp_path / "tampered.rwmodel"
    rewrite_archive(
        source,
        tampered,
        {
            "manifest.json": json.dumps(manifest).encode(),
            "checksums.json": original_checksums,
        },
    )
    with pytest.raises(ModelArchiveError, match="checksum mismatch for manifest.json"):
        load_model(tampered)

    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert load_model(source, expected_sha256=digest) is not None
    with pytest.raises(ModelArchiveError, match="file SHA-256 mismatch"):
        load_model(source, expected_sha256="0" * 64)

    checkpoint = save_checkpoint(tmp_path / "state.rwcheckpoint", make_model())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert load_checkpoint(checkpoint, expected_sha256=digest) is not None
    with pytest.raises(ModelArchiveError, match="file SHA-256 mismatch"):
        load_checkpoint(checkpoint, expected_sha256="0" * 64)


def test_legacy_arrays_only_checksum_fixture(tmp_path):
    source = save_model(make_model(), tmp_path / "source.rwmodel")
    with zipfile.ZipFile(source) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    legacy_checksums = {"arrays.npz": hashlib.sha256(entries["arrays.npz"]).hexdigest()}
    legacy_archive = tmp_path / "legacy.rwmodel"
    with zipfile.ZipFile(legacy_archive, "w") as writer:
        for name, data in entries.items():
            if name == "checksums.json":
                writer.writestr(name, json.dumps(legacy_checksums).encode())
            else:
                writer.writestr(name, data)

    loaded = load_model(legacy_archive)
    assert loaded.archive_manifest["schema_version"] == 1

    corrupted_legacy = tmp_path / "corrupted_legacy.rwmodel"
    entries["arrays.npz"] = b"corrupted array data"
    with zipfile.ZipFile(corrupted_legacy, "w") as writer:
        for name, data in entries.items():
            if name == "checksums.json":
                writer.writestr(name, json.dumps(legacy_checksums).encode())
            else:
                writer.writestr(name, data)
    with pytest.raises(ModelArchiveError, match="checksum mismatch"):
        load_model(corrupted_legacy)

