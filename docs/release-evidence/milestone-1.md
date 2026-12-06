# Milestone 1 evidence — numerical and training hardening

Branch: `feat/research-lab-dashboard`  
Date: 2026-12-06  
Baseline: `ebac37f` (144 tests)

## Result

| Check | Result |
| --- | --- |
| Tests | **202 passed** |
| Ruff (`ruff check .`) | clean |
| Ruff format check | clean |
| `python -m compileall -q src` | clean |
| Secret scan | clean |
| `scripts/verify_installation.py` | OK |
| `rw demo` | end to end, offline |

## What changed

### Target/prediction shape policy

New module `neural_networks/targets.py`:

- `aligned_shape(prediction_shape, target_shape)`
- `prepare_targets(prediction_array, target_array)`
- `align_target(prediction_tensor, target_tensor)`

Allowed conventions:

- `(n,)` with `(n,)`
- `(n, 1)` predictions with `(n,)` targets (promoted)
- `(n,)` predictions with `(n, 1)` targets (flattened)
- identical multi-dimensional shapes

Everything else raises `ShapeError`. The previous silent broadcast of `(n,)`
against `(n, 1)` into `(n, n)` is now impossible.

All losses and the trainer use the policy. `CrossEntropyLoss` keeps its explicit
integer-label `(n,)` path and validates the batch size.

### Loss stability

- BCE-with-logits and cross-entropy are tested at logits of magnitude 1000.
- Loss and gradients remain finite; confident correct predictions have
  near-zero gradients.
- Reference comparison against scikit-learn `log_loss` passes.

### Tensor semantics

- `max` gradient splits ties evenly.
- `clip` masks gradients outside the interval.
- Repeated use of a tensor accumulates gradients.
- Repeated `backward()` now recomputes intermediate buffers from scratch while
  accumulating only on leaf tensors. The documented behaviour is covered by a
  regression test.
- Scalar tensor operations are tested.

### Optimiser lifecycle

- `reset_state()` implemented for SGD, AdaGrad, RMSProp and Adam (AdamW
  inherits).
- State is local to each optimiser instance.
- Reset reproduces the fresh first step exactly.
- Zero-gradient behaviour is tested; AdamW's decoupled decay is explicitly
  excluded from the “zero gradient does not move” invariant.
- Invalid learning rates are tested.

### Trainer lifecycle

- `Trainer.status`: `idle → running → completed | stopped | failed`.
- `Trainer.last_error` records the exception on failure.
- Early stopping produces `stopped`.
- Prediction is read-only: model parameters are byte-identical after inference.
- Dropout is deterministic in inference mode.
- Learning-rate changes are reflected in history.

### Property-based and reference tests

- Hypothesis invariants for sigmoid bounds, softmax distribution, log-sum-exp,
  shape promotion and broadcast gradient shapes.
- Optional scikit-learn comparisons for classification metrics, ROC-AUC with
  ties, log loss, linear regression coefficients and logistic accuracy.

### Repository hygiene

- Whole-repository Ruff check and format check are clean (examples and notebook
  included).
- `scripts/scan_secrets.py` added and wired into the Makefile and CI.
- `.env.example` added with empty placeholders.
- CI updated to compile, lint, format-check, scan secrets, test and run the
  installation smoke check.

## Test count by area

Exact counts from `pytest --collect-only -q`:

| Area | Tests |
| --- | ---: |
| Math engine | 27 |
| Data | 11 |
| Classical models | 8 |
| Tensor/autograd | 23 |
| Numerical gradients, optimisers and references | 28 |
| Training | 15 |
| Evaluation | 8 |
| Diagnostics | 13 |
| Experiments | 8 |
| Benchmarking | 5 |
| Assistant | 10 |
| Visualisation | 11 |
| CLI | 5 |
| Target-shape policy | 23 |
| Property-based | 5 |
| Integration | 2 |
| **Total** | **202** |

## Remaining Milestone 1 gaps

- Full reference parity for every optimiser update against PyTorch is not yet
  included (hand-derived first steps and state tests are).
- Activation snapshot recording is still Milestone 2 work.
- No UI tests exist yet; Streamlit is not installed in the default environment.
