# Archive schema compatibility & fixture maintenance

SKALE model archives (`.rwmodel`) and checkpoints (`.rwcheckpoint`) are designed for long-term backward compatibility.

## Backward Compatibility Rules

1. **Schema Versioning**: Every archive contains a `manifest.json` with `schema_version`. Currently, schema version `1` is supported.
2. **Legacy Checksum Layout**: In earlier releases, `checksums.json` covered only `arrays.npz`. Archives using this legacy layout remain fully supported and validated by `load_model` and `load_checkpoint`.
3. **Tamper Detection**: If any entry listed in `checksums.json` does not match its computed SHA-256 digest, loading fails with a `ModelArchiveError`.

## Maintaining Fixtures for Schema Changes

When modifying the archive or checkpoint schema in future releases:

1. **Keep Legacy Fixtures**: Do not delete existing committed test fixtures. Maintain test cases in `tests/unit/test_serialization.py` verifying that older schema versions and legacy checksum layouts continue to load correctly.
2. **Adding a New Schema Fixture**:
   - Save a minimal model archive or checkpoint under `tests/unit/fixtures/` or dynamically in test helpers without pickled objects.
   - Verify that all checksums and array parameter shapes match.
   - Ensure the new schema version is explicitly tested for both success and corruption/tamper paths.
3. **No Unsafe Fallbacks**: Schema upgrades must never fall back to unsafe deserializers like `pickle`.
