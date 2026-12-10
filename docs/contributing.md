# Contributing

SKALE is a Python-first research library. Contributions should improve
correctness, reproducibility, observability or developer experience without
adding hidden dependencies or unsupported claims.

## Before you start

- Read [Development setup](development-setup.md).
- Read the [stability policy](stability.md) and [public API inventory](api/public_api.md).
- Open an issue or describe the workflow you are improving.
- Keep changes small and reviewable.

## Ground rules

1. **Correctness before speed.** Performance changes need a measured baseline,
   a reference, and equivalence tests.
2. **No silent semantic changes.** Metric definitions, split behaviour, optimiser
   defaults and result schemas are contracts.
3. **Optional stays optional.** Core imports must not require Streamlit,
   Matplotlib, Plotly, PyTorch, scikit-learn, SHAP or an LLM provider.
4. **No unsupported claims.** Benchmarks and diagnostics are evidence, not
   certification. Do not claim safety, alignment or security guarantees.
5. **Data-only serialization.** Never introduce pickle-based model loading from
   untrusted input.
6. **Tests accompany behaviour.** Add positive, negative and edge-case tests.
7. **Docs use real APIs.** Tutorials must be runnable, not pseudocode.

## Pull request checklist

- [ ] `python -m pytest` passes.
- [ ] `ruff check .` and `ruff format --check` pass.
- [ ] `python -m compileall -q src tests examples` passes.
- [ ] New behaviour has tests, including failure paths where relevant.
- [ ] Public API changes update `docs/api/public_api.md` and `CHANGELOG.md`.
- [ ] Optional dependencies remain lazy.
- [ ] No secrets, credentials or private data are committed.
- [ ] Attribution and licence obligations are respected.

## Commit style

Use a short imperative subject that names the change:

```text
Release 1.12.0: developer experience and release engineering
Add group-aware split validation
Fix calibration fold leakage
```

Avoid committing generated build outputs, virtual environments or caches.
