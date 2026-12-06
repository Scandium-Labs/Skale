# Release checklist — 0.8.0 (Compatibility and Performance)

## Gate A — Installability

- [x] Base wheel installs without optional packages.
- [x] Extras install independently.
- [x] Wheel and sdist build.

## Gate B — Compatibility

- [x] Legacy experiment/event payloads load with documented defaults.
- [x] Legacy import paths and `optimization` alias work.
- [x] Extras names are documented; removed names are not silently reintroduced.
- [x] Migration and deprecation policy documented.
- [x] Future schema versions fail explicitly.

## Gate C — Numerical correctness

- [x] K-means fast distance matches brute force.
- [x] All previous numerical tests still pass.
- [x] Breadth layers retain gradient tests.

## Gate D — Performance

- [x] K-means avoids the 3-D distance temporary.
- [x] Performance smoke script exists.
- [x] Performance limitations documented (loop convolution, snapshot policy).
- [ ] CI timing thresholds (deliberately not added; environment not pinned).

## Gate E — Release integrity

- [x] Tests, lint, format, compile and secret scan pass.
- [x] Changelog and release evidence recorded.
- [ ] 1.0.0 API freeze and stability declaration.
