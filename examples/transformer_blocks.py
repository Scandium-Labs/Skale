"""Transformer block demo: positional encoding, feed-forward and encoder stack."""

from __future__ import annotations

import numpy as np

from research_workbench.neural_networks import (
    PositionalEncoding,
    PositionwiseFeedForward,
    Tensor,
    TransformerEncoder,
    TransformerEncoderBlock,
)


def main() -> None:
    rng = np.random.default_rng(0)
    batch, sequence, d_model = 2, 6, 16
    x_values = rng.normal(size=(batch, sequence, d_model))

    inputs = Tensor(x_values, requires_grad=True)
    positional = PositionalEncoding(max_sequence_length=32, d_model=d_model)
    x = positional(inputs)
    print("positional:", x.shape)

    feed_forward = PositionwiseFeedForward(d_model, 32, activation="gelu", seed=0)
    print("feed-forward:", feed_forward(x).shape)

    encoder_block = TransformerEncoderBlock(d_model=d_model, num_heads=4, d_ff=32, seed=0)
    mask = np.triu(np.ones((sequence, sequence)), k=1) * -1e9
    encoded = encoder_block(x, mask=mask)
    print("encoder block:", encoded.shape)

    encoder = TransformerEncoder(num_layers=2, d_model=d_model, num_heads=4, d_ff=32, seed=0)
    stacked = encoder(x, mask=mask)
    print("encoder stack:", stacked.shape, "parameters:", encoder.n_parameters)

    loss = (stacked * stacked).sum()
    loss.backward()
    print("loss:", round(float(loss.data), 4), "gradient flows:", inputs.grad is not None)


if __name__ == "__main__":
    main()
