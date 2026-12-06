# Release evidence — 1.5.0

Date: 2026-12-06  
Branch: `feat/assistant-context-api`  
Baseline: `85bb780` (1.4.0, 338 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **353 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile / secret scan | clean |
| Recurrent example | executes, gradients finite |
| Hyperparameter-search example | executes |
| Transformer example | executes |
| Wheel + sdist | built |
| Clean venv install | version 1.5.0 |
| Optional packages absent | Streamlit, Matplotlib, Plotly, Torch, sklearn |

## Recurrent layers

- RNN, GRU and LSTM cells and batch-first sequence wrappers.
- `return_sequences=True/False`, initial state, `zero_state`.
- Finite gradients for inputs and every parameter.
- Finite-difference check for an RNN cell projection.

## Decoder / cross-attention

- `MultiHeadAttention` accepts separate context.
- `TransformerDecoderBlock` combines causal self-attention, cross-attention and
  feed-forward with pre-norm residuals.
- Causal masking and memory dependence verified.
- Decoder gradients finite.

## Search and robustness

- Cross-validated grid and random search with `SearchResult`.
- Missing-value robustness and distribution-shift evaluation.
- Shift evaluation reports reference, shifted, delta and degradation.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/numerical/test_recurrent_layers.py` | 8 |
| decoder/cross-attention tests | 3 |
| `tests/unit/test_search.py` | 3 |
| extended robustness test | 1 |
| **Total suite** | **353** |

## Known limitations

- Recurrent layers use Python loops; no packing/truncated BPTT.
- No large-scale transformer training or tokenisers.
- Search is grid/random only, no Bayesian or nested CV.
- Robustness covers noise, missing values and one shift comparison; no
  adversarial attacks.

## Build and clean-install evidence

```text
dist/ai_research_workbench-1.5.0-py3-none-any.whl   201 KB
dist/ai_research_workbench-1.5.0.tar.gz             149 KB

version: 1.5.0
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
recurrent example: completed
hyperparameter-search example: completed
```
