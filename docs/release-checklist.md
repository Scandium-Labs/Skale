# Release checklist — 0.5.0 (Benchmarking and Statistical Comparison)

## Gate A — Installability

- [x] Base wheel installs in a clean virtual environment.
- [x] Core imports without Streamlit, Matplotlib, Plotly, Torch or scikit-learn.
- [x] Optional extras install independently.
- [x] Wheel metadata lists only core runtime dependencies.
- [x] Sdist and wheel build.

## Gate B — API quality

- [x] `docs/api/public_api.md` marks stable/experimental/internal surfaces.
- [x] Public import tests pass with optional packages blocked.
- [x] Typed evaluation result schema is documented.
- [x] Experiment manifest schema is documented.
- [x] Runtime version matches distribution metadata.

## Gate C — Numerical correctness

- [x] Finite-difference gradient tests pass.
- [x] Hand-derived optimiser tests pass.
- [x] Extreme-logit loss tests pass.
- [x] Target-shape policy tests pass.
- [x] Logits are converted with stable sigmoid before probability thresholds.

## Gate D — Research workflow

- [x] Python-only quickstart runs end to end.
- [x] Evaluation results carry split identity and metric metadata.
- [x] Diagnostics provide evidence, limitations and proposed experiments.
- [x] Experiment records include split manifest and artifact references.
- [x] Benchmarks use paired seeds with confidence intervals and effect sizes.
- [x] Multiple comparisons receive Holm correction within each metric.
- [x] Proposals require approval and never execute themselves.

## Gate E — Observability

- [x] Events are versioned and JSONL-persistable.
- [x] Snapshots are bounded, checksummed and versioned.
- [x] Capture and rendering are read-only.

## Gate F — Documentation

- [x] Evaluation tutorial updated for typed results.
- [x] Experiment/artifact guide added.
- [x] ADR 009 records the typed-result/manifest decision.
- [x] Release evidence recorded.
- [x] Benchmark statistics tutorial (0.5.0).
- [ ] Assistant context API guide (0.6.0).

## Gate G — Release integrity

- [x] No secrets tracked; secret scan clean.
- [x] Attribution and licence present.
- [x] Changelog updated.
- [ ] Hosted deployment smoke test (out of scope for library release).
- [ ] Safe training cancellation (documented limitation).
