# Model archive format (`.rwmodel`)

A `.rwmodel` file is a data-only ZIP container for inference. It never contains
pickled objects, Python class paths or executable code.

## Layout

```text
model.rwmodel
    manifest.json          schema, provenance, parameter table
    architecture.json      ordered layer types and configuration
    arrays.npz             model parameter arrays
    checksums.json         SHA-256 of arrays.npz
```

## `manifest.json`

| Field | Meaning |
| --- | --- |
| `schema_version` | Archive format version (currently `1`) |
| `model_type` | `Sequential` in this release |
| `package_version` | SKALE package version that wrote the file |
| `created_at` | UTC timestamp |
| `metadata` | Caller-supplied JSON object (experiment id, notes) |
| `preprocessing` | Optional preprocessing description |
| `class_labels` | Optional ordered label list |
| `parameters` | `name -> {shape, dtype}` table used for validation |

## `architecture.json`

An ordered list of layer descriptors:

```json
[
  {"type": "Dense", "config": {"in_features": 2, "out_features": 4, "bias": true}},
  {"type": "ReLU", "config": {}},
  {"type": "Dense", "config": {"in_features": 4, "out_features": 1, "bias": true}}
]
```

Supported operations in schema version 1:

- `Dense`
- `Dropout`
- `LayerNorm`
- `Embedding`
- `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `ELU`, `GELU`, `Softmax`, `Flatten`

Unsupported layers (for example `Conv2D`, `BatchNorm1d`, recurrent and attention
layers) are rejected explicitly. `BatchNorm1d` is excluded because its running
statistics are not part of `state_dict` in this release; serialising it without
those buffers would silently change inference.

## Writing and reading

```python
from research_workbench.serialization import load_model, save_model

save_model(
    model,
    "classifier.rwmodel",
    metadata={"experiment": "exp-42"},
    preprocessing={"scaler": "standard", "fit_split": "train"},
    class_labels=["negative", "positive"],
)

restored = load_model("classifier.rwmodel")
```

The loader exposes metadata as attributes after validation:

- `archive_manifest`
- `archive_metadata`
- `archive_preprocessing`
- `archive_class_labels`

## Training checkpoints are different

Training checkpoints use `.rwcheckpoint` and a separate API
(`save_checkpoint` / `load_checkpoint`). A checkpoint adds optimizer state and
resume metadata and is not interchangeable with an inference archive.

## Versioning

- Version `1` is the supported format in the 1.11.x line.
- Unknown or future `schema_version` values raise `ModelArchiveError`.
- Parameter names, shapes and dtypes must match the manifest exactly; there is no
  silent reinterpretation of layouts.
