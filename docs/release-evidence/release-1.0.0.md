# Release 1.0.0 (skale.ai) — SKALE namespace and model adapters

**Release date:** 2026-12-11
**Base:** 1.13.0 (`63892b5`)
**Branch:** `main`

## Scope

1.0.0 is the first release of the `skale.ai` distribution and a naming and
capability release:

1. the primary distribution becomes `skale.ai`;
2. the primary import namespace becomes `skale`;
3. capability-aware model adapters are added;
4. `research_workbench`, `ai-research-workbench` installs from 1.x and the `rw`
   command remain functional compatibility surfaces.

No experiment, event, snapshot, `.rwmodel` or `.rwcheckpoint` schema changed.

## Naming migration

| Surface | Previous | 1.0 primary | Compatibility |
| --- | --- | --- | --- |
| Install | `ai-research-workbench` | `skale.ai` | 1.x release remains installable |
| Import | `research_workbench` | `skale` | `research_workbench` aliases the same modules |
| CLI | `rw` | `skale` | `rw` remains available |

`skale/__init__.py` re-exports the public surface and alias-resolves
`skale.<submodule>` to `research_workbench.<submodule>`.

## Model adapters

| Adapter | Capabilities |
| --- | --- |
| `PredictionAdapter` | `predict`, `predict_proba`, `decision_function` when available |
| `NativePredictionAdapter` | Native estimator wrapper |
| `SklearnPredictionAdapter` | scikit-learn-compatible contract without importing sklearn |
| `GenerativeAdapter` / `LocalGenerativeAdapter` | `generate`, declared settings, seed passing, output limits |
| `SequentialInspectionAdapter` | `predict`, `activations`, `gradients`, `layers` with state restoration |
| `RemoteAdapter` | Explicit opt-in, retries, response validation, secret redaction |

### Capability enforcement

`BenchmarkProtocol.required_capabilities` is checked before any case executes. A
suite requiring `activations` or `gradients` fails with `CapabilityError` for a
plain estimator adapter instead of silently omitting the evaluation.

### State safety

`SequentialInspectionAdapter` restores:

- training/evaluation mode for every module;
- recorded input/output shapes;
- parameter gradients after gradient extraction.

It never changes parameter values or fits the model.

### Remote safety

- Network access is disabled unless `allow_network=True`.
- Only the case-derived payload is sent.
- Credentials are excluded from `identity()`, run provenance and descriptors.
- Responses must be text or an explicit output mapping.
- Retries are bounded and errors normalise to `AdapterError`.

## Tests

`tests/unit/test_adapters.py` covers prediction methods, generative settings and
output limits, sequential metadata/activations/gradients, state restoration,
capability mismatch before execution, remote opt-in, payload construction,
retries, response validation, secret redaction, provenance and optional-import
isolation.

`tests/public_api/test_skale_namespace.py` covers version consistency, shared
objects, submodule aliasing, both console scripts and optional-import isolation.

## Recorded verification (2026-12-11)

Environment: Linux x86_64, Python 3.13.9, NumPy 2.5.3.

| Check | Result |
| --- | --- |
| `pytest` | **465 passed, 1 skipped** (opt-in external install) |
| `ruff check .` | passed |
| `ruff format --check` | 228 files formatted |
| `compileall` | passed |
| Secret scan | no obvious secrets found |
| `twine check` | wheel and sdist PASSED |
| Clean-venv wheel install | `skale` and `research_workbench` report 1.0.0 |
| CLI | `skale version`, `rw version`, `skale --version` and `rw --version` work |
| Example | `examples/model_adapters.py` exit 0 |
| External workflow | suite hash `0c3d773d605d8a17`, 10 executions, no optional imports |

### Artifacts

```text
d3580496fa3a7b8f2e304d7969cab529cc92955d7cc99dc7c599fcb8b485867c  skale_ai-1.0.0-py3-none-any.whl  (240 KB)
7ca7373eb9599c654d2e6804afaa5e2914b8bc12f7849edf9a9fa880fc05e82e  skale_ai-1.0.0.tar.gz      (192 KB)
```

## Known limitations

- Adapters are not a capability registry with plugin discovery; callers select an
  adapter explicitly.
- No PyTorch, Hugging Face or provider SDK ships in core. Framework adapters
  beyond the sklearn-compatible contract remain future work.
- Remote adapters accept an injected transport; no concrete provider client or
  rate-limit scheduler is bundled.
- Remote checksums identify artifacts; they do not authenticate a provider or
  attest to data handling.
- `timeout_seconds` remains metadata; remote adapters enforce their own timeout,
  while local adapters do not cancel runaway Python calls.
- Benchmark packs and cross-run comparison remain 1.15/1.16 roadmap work.
- The compatibility shim means both namespaces are importable; new code should
  use `skale`.


## Pre-release audit records

- [Pre-release baseline](pre-release-baseline.md)
- [Pre-release test matrix](pre-release-test-matrix.md)
- [Pre-release security audit](../security/pre-release-security-audit.md)
- [Pre-release documentation audit](pre-release-documentation-audit.md)
- [Pre-release external-user dry run](pre-release-external-review.md)

## Release review

```text
Product: SKALE
Version: 1.0.0
Branch: main
Freeze commit: ed41e35
Audit fixes: CLI --version, sdist project files, primary docs imports, archive dtype allow-list, remote response limits, portability/audit CI
Working tree: clean at final verification
Tests: 465 passed, 1 skipped
Optional extras: visualization 11, reference 8, dashboard 10
Lint/format: PASS
Compile: PASS
Secret scan: PASS
Docs build: PASS (strict)
Examples: PASS (18/18)
Wheel build: PASS
Sdist build: PASS
Twine check: PASS
Clean wheel install: PASS
Clean sdist install: PASS
External workflow: PASS
Release workflow review: completed; tag triggers publication
Tag/publication: NOT PERFORMED (requires explicit owner approval)
```

## Final release gate

- [x] Repository and remote state verified.
- [x] No release tags exist.
- [x] Version metadata and wheel metadata are 1.0.0 / `skale.ai`.
- [x] Primary and compatibility imports verified.
- [x] Both CLI names verified, including `--version`.
- [x] Full test suite reproduced.
- [x] Optional extras exercised.
- [x] Wheel and sdist installed in clean environments.
- [x] External workflow passed.
- [x] Documentation built with `--strict`.
- [x] Examples executed.
- [x] Secret scan clean.
- [x] Security and documentation audits recorded.
- [x] Sdist contains README, LICENSE, CHANGELOG, SECURITY and ATTRIBUTION.
- [ ] Independent external reviewer walkthrough (internal dry run completed; independent review open).
- [ ] Dependency-vulnerability scan, if required by release policy.
- [ ] Explicit release-owner approval.
- [ ] Create `v1.0.0` tag and publish.
