# Transformer blocks (1.3.0)

These are composable building blocks, not a complete language model. Tokenisation,
large-scale training, pretrained weights and decoder cross-attention are out of
scope.

## Positional encoding

Fixed sinusoidal encoding:

$$
PE(pos, 2i)=\sin\left(\frac{pos}{10000^{2i/d}}\right),\qquad
PE(pos, 2i+1)=\cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

`PositionalEncoding(max_sequence_length, d_model)` adds the encoding to an input
of shape `(batch, sequence, d_model)`. It has no trainable parameters and raises
when the sequence exceeds the configured maximum.

## Position-wise feed-forward

`PositionwiseFeedForward(d_model, d_ff, activation="relu"|"gelu", dropout=...)`

$$
\mathrm{FFN}(x)=\mathrm{Dense}_{d_{ff}\to d}( \mathrm{activation}(\mathrm{Dense}_{d\to d_{ff}}(x)))
$$

The same transform is applied at every position. Dropout is active only in
training mode.

## Encoder block

`TransformerEncoderBlock(d_model, num_heads, d_ff=4*d_model, dropout=0.0)`

Pre-norm residual form:

$$
x \leftarrow x + \mathrm{Attention}(\mathrm{LayerNorm}(x), mask)
$$
$$
x \leftarrow x + \mathrm{FFN}(\mathrm{LayerNorm}(x))
$$

`mask` is additive (`0` / `-inf`) or boolean (`True` = allowed). A causal mask is
verified by changing future tokens and asserting earlier outputs are unchanged.

`TransformerEncoder(num_layers, ...)` stacks blocks with independent parameters.

## Decoder and cross-attention

`MultiHeadAttention` accepts an optional `context`:

```python
attended = attention(decoder_state, context=encoder_memory, mask=cross_mask)
```

`TransformerDecoderBlock` performs:

1. masked self-attention (causal);
2. cross-attention over encoder memory;
3. position-wise feed-forward.

Each sublayer is residual and pre-norm. `TransformerDecoder` stacks blocks and
accepts `self_mask` and `cross_mask`. Cross-attention changes when the memory
changes; causal self-attention leaves earlier positions unchanged when future
tokens change.

## Example

```bash
python examples/transformer_blocks.py
```

## Shape contract

| Input | Output |
| --- | --- |
| `(batch, sequence, d_model)` | `(batch, sequence, d_model)` |
| mask `(sequence, sequence)` | broadcast over batch and heads |
| mask `(batch, 1, sequence, sequence)` | supported by the attention primitive |

`d_model` must be divisible by `num_heads`.

## Tests

- exact positional values and gradient flow;
- sequence-length rejection;
- feed-forward shape and parameter count;
- encoder shape and causal-mask invariance;
- finite gradients for inputs and parameters;
- stacked encoder shape and parameter discovery;
- invalid head count.

## Deferred

- GRU/LSTM and vanilla recurrent layers (staged after transformer blocks).
- positional embeddings instead of fixed encoding;
- decoder block and cross-attention;
- tokenisers, training scripts and pretrained models.
