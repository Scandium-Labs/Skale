# Release checklist — 0.3.0 (Python Library Engineering)

## Gate A — Installability

- [x] Base wheel installs in a clean virtual environment.
- [x] Core imports without Streamlit, Matplotlib, Plotly, Torch or scikit-learn.
- [x] `visualization` and `dashboard` extras are separate.
- [x] Wheel metadata lists only NumPy, SciPy, Pandas and Typer as core deps.
- [x] Sdist and wheel build.

## Gate B — API quality

- [x] `docs/api/public_api.md` marks stable/experimental/internal surfaces.
- [x] Public imports are tested in a subprocess with optional packages blocked.
- [x] Optional dependency errors name the extra to install.
- [x] Runtime version matches distribution metadata.
- [x] Canonical `optimisation` module has a US-spelling alias.

## Gate C — Numerical correctness

- [x] Finite-difference gradient tests pass.
- [x] Hand-derived optimiser tests pass.
- [x] Extreme-logit loss tests pass.
- [x] Target-shape policy tests pass.
- [x] Reference comparisons are optional and configured correctly.

## Gate D — Research workflow

- [x] Python-only quickstart: data → train → observe → evaluate → diagnose →
  experiment record → report.
- [x] Quickstart runs in CI without Streamlit or plotting.
- [x] Events and snapshots are usable without the dashboard.
- [x] Diagnostics provide evidence, causes and limitations.
- [x] Proposal schema requires approval and validation-only selection.

## Gate E — Observability

- [x] Event schema is versioned and JSONL-persistable.
- [x] Snapshot metadata is versioned and checksummed.
- [x] Snapshot memory is bounded by policy.
- [x] Capture and rendering are read-only.

## Gate F — Documentation

- [x] Installation/quickstart documented.
- [x] Public API inventory documented.
- [x] Architecture module map and ADRs exist.
- [x] Release evidence recorded for 0.3.0.
- [ ] Typed `EvaluationResult` tutorial (0.4.0).
- [ ] Benchmark statistics tutorial (0.5.0).

## Gate G — Release integrity

- [x] No secrets tracked; secret scan clean.
- [x] Attribution and licence present.
- [x] Changelog updated.
- [x] Release evidence stored.
- [ ] Hosted deployment smoke test (out of scope for the library release).
- [ ] Safe training cancellation (documented limitation).
