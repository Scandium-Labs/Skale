# Release checklist — 1.6.0 (Model Cards and Split Comparison)

## Gate A — Installability

- [x] Base wheel installs without optional packages.
- [x] Extras remain separate.
- [x] Wheel and sdist build.

## Gate B — Reporting

- [x] Model card uses recorded evidence only.
- [x] Missing evidence is reported as missing.
- [x] Config, metrics, diagnostics, artifacts and limitations are included.
- [x] Save-to-file works.
- [x] Split comparison detects hash/count/seed differences.

## Gate C — Correctness

- [x] Card content tested.
- [x] Optional evaluation inclusion tested.
- [x] Missing-diagnostics path tested.
- [x] Split comparison compatibility tested.
- [x] No metrics recalculated during rendering.

## Gate D — Release integrity

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Changelog and release evidence recorded.
- [x] API inventory and docs updated.
