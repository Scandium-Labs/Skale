# Baseline evidence — Workbench 0.1.0

Recorded from the actual development machine before Phase 8 work.

## Identity

| Field | Value |
| --- | --- |
| Repository root | `/home/shamique/projects/ai-research-workbench` |
| Baseline commit | `ebac37f2c4626dbef138be76d9d6fde3313cde94` (`ebac37f`) |
| Baseline branch | `master` |
| Working branch created after audit | `feat/research-lab-dashboard` |
| Working tree before audit | clean (`git status --short` empty) |
| Audit date | 2026-12-06 |

## Environment

| Component | Version |
| --- | --- |
| Python | 3.13.9 |
| pip | 26.3 |
| OS | Linux 7.0.0-42-generic, x86_64, glibc 2.43 |
| NumPy | 2.5.3 |
| SciPy | 1.18.1 |
| Pandas | 2.3.3 |
| Matplotlib | 3.10.6 |
| Plotly | 6.3.0 |
| scikit-learn | 1.7.2 |
| PyTorch | 2.6.0+cu124 (CUDA available) |

## Commands and results

### Tests

```bash
python -m pytest
```

Result: **144 passed in 12.06s**, exit code 0.

One harmless warning appears at interpreter shutdown: Matplotlib reports that the
animation object used in the visualisation smoke test was deleted without
rendering. The animation callback itself is exercised; no rendering artifact is
expected.

### Lint

```bash
ruff check src tests   # passed
ruff check .           # initially reported 4 issues outside src/tests
```

Initial whole-repository findings:

- `examples/assistant_demo.py` — import not at top of file (E402)
- `examples/neural_network.py` — unused NumPy import (F401)
- `examples/optimiser_lab.py` — unused loop variable (B007)
- `notebooks/01_from_math_to_model.ipynb` — unsorted import block (I001)

These were fixed as baseline hygiene before any functional change. After the
fix:

```bash
ruff check .   # All checks passed
```

### CLI

```bash
rw doctor
```

Output:

```text
python       3.13.9
platform     Linux-7.0.0-42-generic-x86_64-with-glibc2.43
numpy        2.5.3
scipy        1.18.1
pandas       2.3.3
matplotlib   3.10.6
plotly       6.3.0
sklearn      1.7.2
torch        2.6.0+cu124
cuda         True
```

```bash
rw demo --output /tmp/rw_baseline_demo --epochs 20
```

Result: completed end to end, created experiment `exp_3dd287afa2cc`, wrote
`/tmp/rw_baseline_demo/report.html`. No network or API key required.

### Package install

Editable install previously completed with `pip install -e . --no-deps`; the
baseline run used that installation. `pip show ai-research-workbench` reports
version `0.1.0`.

## Known failures, skips and caveats

- No test failures or skips.
- The reported "144 passing" figure is confirmed on this machine.
- The demo uses synthetic data; its metrics are not generalisable.
- The demo intentionally trains on a synthetic split and uses a separate
  validation split; the test set is only used for the final metrics.
- The animation GC warning is cosmetic and does not affect test outcomes.
- The baseline did not exercise any optional AI provider or network call.

## Source provenance

The workbench adapts patterns from:

- **AI Maths Labs / FROM ZERO** — optimiser update equations, autograd graph
  design, experiment metadata conventions.
- **SK-AutoD** — rule-based training-curve diagnostics thresholds and phrasing.
- **arams** — provider-agnostic LLM adapter shape.

See `ATTRIBUTION.md`. The repository does not vendor the source projects wholesale;
it is an independent implementation with adapted patterns.

## Baseline conclusion

The reported baseline is reproducible. The next work proceeds on
`feat/research-lab-dashboard` with the working tree clean and the full test suite
green.
