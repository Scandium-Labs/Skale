# Serialization compatibility

## Supported versions

| Artifact | Extension | Schema | Status |
| --- | --- | --- | --- |
| Inference archive | `.rwmodel` | 1 | stable for 1.11.x |
| Training checkpoint | `.rwcheckpoint` | 1 | stable for 1.11.x |
| Legacy training checkpoint | `.npz` via `research_workbench.training` | unversioned | supported, frozen |

## Reading older files

Only schema version `1` exists at 1.11.0, so there are no earlier archive
versions to migrate. When a new schema is added:

- older supported versions load through an explicit conversion path;
- converted layouts are never silently reinterpreted;
- unsupported future versions raise `ModelArchiveError` with the found version.

## Writing forward

`save_model` and `save_checkpoint` always write the current schema version.
Applications that need long-term storage should record the `package_version` and
`schema_version` from the manifest alongside the artifact.

## Model families

Schema version `1` supports `Sequential` models composed of the operations listed
in [archive-format.md](archive-format.md). Classical estimators (linear/logistic
regression, trees, forests, SVM, boosting) and convolutional, recurrent or
attention networks are not yet serializable. Attempting to save them fails
explicitly instead of producing a partial or misleading archive.

## Relationship to other artifacts

An inference archive may reference other evidence in its `metadata`:

- experiment id;
- model-card location;
- split manifest hash;
- source commit;
- package version.

These references are informational. The archive does not embed raw training data
by default.

## Deprecation

The legacy `.npz` checkpoint helpers in `research_workbench.training` remain
functional. New code should prefer `research_workbench.serialization` for
versioned, validated artifacts. Removal of the legacy helpers would follow the
general deprecation policy in [../stability.md](../stability.md).
