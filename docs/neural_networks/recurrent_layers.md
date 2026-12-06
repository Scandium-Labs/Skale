# Recurrent layers (1.5.0)

Batch-first sequence layout: `(batch, sequence, input_size)`. Wrappers return
`(outputs, state)`; LSTM state is `(hidden, cell)`.

## Cells

- `RNNCell`: `h_t = tanh(x_t W_x + h_{t-1} W_h + b)`
- `GRUCell`: reset/update gates and a candidate state
- `LSTMCell`: input/forget/candidate/output gates and a cell state

Each cell uses dense projections and the existing autograd engine. Gates use
stable sigmoid/tanh operations.

## Sequence wrapper

```python
from research_workbench.neural_networks import RNN, Tensor

model = RNN(input_size=32, hidden_size=64, cell="gru", seed=0)
outputs, state = model(Tensor(x))   # x: (batch, sequence, 32)
```

- `cell="rnn" | "gru" | "lstm"`.
- `return_sequences=True` → `(batch, sequence, hidden)`.
- `return_sequences=False` → final hidden `(batch, hidden)`.
- `zero_state(batch_size)` creates an initial state.
- `initial_state` can be supplied for continuation.

## Tests

- Shapes and final-only outputs.
- Finite gradients for inputs and every parameter in all three cell types.
- Reproducibility under a fixed seed.
- A finite-difference check for an RNN cell projection.

## Limitations

- Python loop over sequence; slow for long sequences.
- No variable-length masking or packed sequences.
- No truncated BPTT or beam search.
- No optimised fused kernels.
