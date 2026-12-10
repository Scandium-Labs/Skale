# Release 1.11.0 — Safe model archives and checkpoints

**Release date:** 2026-12-10
**Base:** 1.10.0
**Branch:** `feat/skale-branding`

## Scope

1.11.0 adds a versioned, data-only serialization boundary. It introduces two
separate artifacts so inference does not imply resumable training.

| Artifact | API | Contents |
| --- | --- | --- |
| `.rwmodel` | `save_model` / `load_model` | Architecture, parameters, preprocessing, labels, metadata |
| `.rwcheckpoint` | `save_checkpoint` / `load_checkpoint` | Parameters, optimizer state, metadata |

## Format

Both are ZIP containers with:

- `manifest.json` — schema version, package version, provenance, validation tables;
- `arrays.npz` — NumPy arrays loaded with `allow_pickle=False`;
- `checksums.json` — SHA-256 of `arrays.npz`.

Inference archives additionally contain `architecture.json` describing an ordered
list of supported layer types.

## Safety controls

- No pickle and no objects in arrays.
- Whitelisted layer operations only.
- Fixed entry set, duplicate rejection, traversal rejection.
- Compressed and uncompressed size limits plus entry-count limits.
- Schema-version, model-type, parameter-name, shape and dtype validation.
- Checksum verification before model construction.
- Single exception type, `ModelArchiveError`.

## Supported operations

`Dense`, `Dropout`, `LayerNorm`, `Embedding`, `ReLU`, `LeakyReLU`, `Sigmoid`,
`Tanh`, `ELU`, `GELU`, `Softmax`, `Flatten` inside `Sequential`.

Unsupported families fail explicitly. `BatchNorm1d` is deliberately excluded
because its running statistics are not currently in `state_dict`.

## Verification

- Round-trip prediction equivalence for model archives.
- Fresh-subprocess load and inference.
- Fresh-subprocess checkpoint restore with optimizer step count.
- Negative tests: checksum, schema, unknown layer, missing entry, path traversal,
  duplicate entry, size limit, dtype mismatch, shape mismatch, unsupported model.
- Checkpoint negative tests: version, checksum, missing file.

## Known limitations

- Only `Sequential` inference models are supported.
- Checkpoints do not store architecture.
- Checksums are integrity checks, not signatures.
- Preprocessing is described, not executed; the caller must apply it.
- No model-card embedding yet; model cards are referenced through metadata.
