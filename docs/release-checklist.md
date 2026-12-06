# Release checklist — 1.0.0 (Stable Python Library)

## Gate A — Installability

- [x] Base wheel installs into a clean virtual environment.
- [x] Core imports without Streamlit, Matplotlib, Plotly, Torch or sklearn.
- [x] Optional extras install independently.
- [x] Wheel and sdist build.

## Gate B — API quality

- [x] Public API inventory marks stable/experimental/internal surfaces.
- [x] Stable inventory test passes.
- [x] Version matches distribution metadata.
- [x] Optional dependency errors are actionable.
- [x] Migration and deprecation policy documented.

## Gate C — Numerical correctness

- [x] Finite-difference gradients pass.
- [x] Hand-derived optimiser tests pass.
- [x] Extreme-value loss tests pass.
- [x] Target-shape policy tests pass.
- [x] K-means fast distance matches brute force.
- [x] Conv/attention/embedding gradients tested.

## Gate D — Research workflow

- [x] Python-only quickstart runs end to end.
- [x] Typed evaluation carries split identity.
- [x] Diagnostics provide evidence, limitations and proposals.
- [x] Experiment manifests, split hashes and artifacts are recorded.
- [x] Paired benchmark statistics are available.

## Gate E — Observability

- [x] Events/snapshots are versioned and bounded.
- [x] Capture and rendering are read-only.

## Gate F — Documentation

- [x] Installation, quickstart, API, algorithms, neural layers, evaluation,
  diagnostics, benchmarking, experiments, compatibility, performance and
  stability documentation exist.
- [x] Release evidence recorded.
- [x] Changelog updated.

## Gate G — Release integrity

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Attribution and licence present.
- [x] No secrets tracked.
- [ ] Hosted deployment smoke test (outside the library release).
- [ ] Safe training cancellation (documented limitation, not a 1.0 API gate).
