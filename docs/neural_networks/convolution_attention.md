# Convolution, pooling, embedding and attention (0.7.0)

These layers extend the NumPy autograd engine under the same `Module` contract.
All support `output_shape()` and are covered by finite-difference gradient tests
for their core differentiable operations.

## Embedding

Maps integer indices to dense vectors. The lookup is not differentiable with
respect to indices; gradients scatter-add into the embedding table:

$$
E \leftarrow E + \operatorname{scatter}(dL/dE_{\text{lookup}})
$$

```python
from research_workbench.neural_networks import Embedding, Tensor

embedding = Embedding(num_embeddings=100, embedding_dim=16, seed=0)
vectors = embedding(Tensor(indices))   # (batch, sequence, 16)
```

Indices must be integer-valued and within range; the layer raises otherwise.

## Conv2D

For input `(N, C, H, W)` and weight `(out_channels, C, kh, kw)`:

$$
y[n,o,i,j] = b[o] + \sum_{c,k_i,k_j} x[n,c,i s_h+k_i,j s_w+k_j]\,w[o,c,k_i,k_j]
$$

```python
from research_workbench.neural_networks import Conv2D, MaxPool2D

conv = Conv2D(in_channels=1, out_channels=8, kernel_size=3, padding=1, seed=0)
pool = MaxPool2D(kernel_size=2)
```

- Supports stride, zero padding and optional bias.
- Output shape is computed without running data.
- Forward/backward use explicit loops for clarity. This is a research/teaching
  implementation, not a high-performance kernel.
- Gradients are verified against central finite differences for weights and bias.

## MaxPool2D

Pools each window to its maximum and routes the incoming gradient to the selected
position (first maximum on ties).

- No learned parameters.
- Output shape follows the same geometry formula as convolution.
- Padding is supported; a window consisting only of padding yields `-inf` and is
  therefore not a meaningful configuration.

## Scaled dot-product attention

$$
\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d}} + M\right)V
$$

`scaled_dot_product_attention(query, key, value, mask=None)` supports batched
leading dimensions. Masks are additive (`0` / `-inf`) or boolean (`True` means
allowed).

## MultiHeadAttention

```python
from research_workbench.neural_networks import MultiHeadAttention

attention = MultiHeadAttention(d_model=64, num_heads=8, seed=0)
output = attention(x, mask=causal_mask)   # (batch, sequence, 64)
```

- Splits features into heads, applies scaled dot-product attention, merges heads,
  then applies an output projection.
- `d_model` must be divisible by `num_heads`.
- A causal mask is verified by changing future tokens and asserting earlier
  outputs are unchanged.

## Limitations

- Conv2D/MaxPool2D use Python loops; large images will be slow.
- No dilation, groups or transposed convolution yet.
- No dropout inside attention, no positional encoding and no full transformer
  block yet.
- Attention memory scales with `sequence²`.
- Gradient tests cover the operations above, not every possible configuration.
