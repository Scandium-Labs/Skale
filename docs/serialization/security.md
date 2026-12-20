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
| Corrupted entries | SHA-256 checksums cover `manifest.json`, `architecture.json` and `arrays.npz` (legacy archives may cover only `arrays.npz`) |
| Tampered manifests | Optional `expected_sha256` pins the complete file digest from a trusted channel |
| Shape/dtype confusion | Manifest, inner `.npy` header and loaded array shape/dtype must agree |
| Huge declared architectures | `max_elements` rejects excessive parameter counts before any layer is built |
| Hostile optimizer state | Checkpoint restore accepts only each optimizer's declared state keys and validates scalar/array values |
| Malformed JSON or configs | All parse and construction failures raise `ModelArchiveError`; non-finite JSON constants are rejected |
| Non-atomic saves | Archives and checkpoints are serialised first and replaced atomically, so failed saves preserve existing files |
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

Embedded checksums detect accidental corruption and unauthorised edits to the
manifest, architecture and arrays when the attacker does not recompute them.
They are not a signature and do not authenticate the archive author, because an
attacker who can rewrite the whole file can rewrite the checksums too. Pass
`expected_sha256=` to `load_model` or `load_checkpoint` with a digest obtained
out-of-band when you need integrity against file replacement.

## Verification layers

- **Embedded Archive Checksums**: SHA-256 digests inside `.rwmodel` and `.rwcheckpoint` files protecting against data corruption.
- **PyPI Build Attestations**: Sigstore provenance signatures proving wheels/sdists were built directly by official GitHub Actions.
- **External Signatures / Digests**: Out-of-band SHA-256 hashes (`expected_sha256`) or cosign signatures verifying file identity.

`load_model` defaults to `max_archive_bytes=100_000_000`, `max_entries=100`,
`max_decompressed_bytes=1_000_000_000` and `max_elements=100_000_000`.
`load_checkpoint` uses the same decompression and element budgets with larger
archive and entry limits. Both budgets are checked before NumPy materialises
array data or any layer is constructed.

## Loading checklist

1. Confirm the archive source is expected.
2. Keep the default size and entry limits unless you have a reason to change them.
3. Inspect `archive_manifest` and `archive_metadata` after loading.
4. Validate preprocessing separately before applying it to real data.

## Trainer checkpoints

`.rwcheckpoint` files use the same container, checksum and opt-in digest
validation. Restoring optimizer state accepts only the keys declared in the
optimizer's `STATE_KEYS` allow-list, requires floating finite arrays, validates
scalar types and applies changes only after every value passes. A checkpoint
does not restore model architecture; the caller must construct a compatible
model first.
