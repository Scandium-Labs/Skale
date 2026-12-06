# Release evidence — 1.3.0

Date: 2026-12-06  
Branch: `feat/assistant-context-api`  
Baseline: `adc6b46` (1.2.0, 322 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **329 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile / secret scan | clean |
| `examples/transformer_blocks.py` | executes, gradients flow |
| Wheel + sdist | built |
| Clean venv install | version 1.3.0 |
| Optional packages absent | Streamlit, Matplotlib, Plotly, Torch, sklearn |

## Transformer components

- `PositionalEncoding`: fixed sinusoidal encoding, no parameters, sequence-limit
  validation.
- `PositionwiseFeedForward`: two dense projections, ReLU/GELU, optional dropout.
- `TransformerEncoderBlock`: pre-norm residual attention + feed-forward.
- `TransformerEncoder`: stack of blocks.
- Causal mask: changing future tokens leaves earlier outputs unchanged.
- Gradients are finite for inputs and all block parameters.

Parameter count for a 2-layer, d_model=16, d_ff=32, 4-head encoder: 4448 in the
example configuration.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/numerical/test_transformer_blocks.py` | 7 |
| **Total suite** | **329** |

## Known limitations

- No RNN/GRU/LSTM yet; staged later.
- No decoder block or cross-attention.
- No tokenizer, language-model training or pretrained weights.
- Attention memory grows with sequence².
