# Serialization security

Model archives are treated as untrusted input even when they come from a
collaborator. Loading must not become an arbitrary code-execution path.

## Threats considered

| Threat | Control |
| --- | --- |
| Pickle deserialization code execution | No pickle. Arrays load with `allow_pickle=False` |
| Import of arbitrary classes | Architecture is a whitelist of supported operations |
| Path traversal / ZIP slip | Entries must be in the fixed allowed set; `..` and absolute paths rejected |
| Duplicate or unexpected entries | Entry names are checked for duplicates and exact set membership |
| ZIP bombs / oversized archives | Compressed and total uncompressed size limits |
| Nested NPZ bombs | Inner ZIP directory, `.npy` headers and a decompression budget are validated before NumPy allocates arrays |
| Excess entry count | Entry-count limit in both the outer archive and the inner NPZ |
| Corrupted parameters | SHA-256 checksum over `arrays.npz` |
| Shape/dtype confusion | Manifest, inner `.npy` header and loaded array shape/dtype must agree |
| Object arrays | Rejected during header validation and after loading |
| Encrypted or directory entries | Rejected |
| Unsupported future format | Explicit `ModelArchiveError` |

## Guarantees and non-guarantees

Guaranteed for the supported operation subset:

- no Python object reconstruction;
- no evaluation of strings from the archive;
- validation before the model is returned;
- a single documented exception type (`ModelArchiveError`).

Not guaranteed:

- that a valid archive contains a *good* or *safe* model;
- that numeric values are finite or semantically sensible;
- protection against a caller who deliberately lowers the size limits;
- integrity against an attacker who can rewrite both the data and the checksum.

Checksums detect accidental corruption. They are not a signature and do not
authenticate the archive author. Use an external signature or hash published
through a trusted channel when provenance matters.

`load_model` defaults to `max_archive_bytes=100_000_000`, `max_entries=100` and
`max_decompressed_bytes=1_000_000_000`. `load_checkpoint` uses the same
decompression budget with larger archive and entry limits. The decompression
budget is checked against the inner ZIP directory and each `.npy` header before
any array data is read.

## Loading checklist

1. Confirm the archive source is expected.
2. Keep the default size and entry limits unless you have a reason to change them.
3. Inspect `archive_manifest` and `archive_metadata` after loading.
4. Validate preprocessing separately before applying it to real data.

## Trainer checkpoints

`.rwcheckpoint` files use the same container and validation approach. Restoring
optimizer state validates attribute existence, list lengths and array shapes
before assigning values. A checkpoint does not restore model architecture; the
caller must construct a compatible model first.
