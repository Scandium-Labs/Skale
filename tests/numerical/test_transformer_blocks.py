"""Tests for positional encoding, feed-forward and transformer encoder blocks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from research_workbench.neural_networks import (
    PositionalEncoding,
    PositionwiseFeedForward,
    Tensor,
    TransformerEncoder,
    TransformerEncoderBlock,
)


def test_positional_encoding_values_and_shape():
    encoding = PositionalEncoding(max_sequence_length=8, d_model=4)
    assert encoding.encoding.shape == (8, 4)
    assert np.allclose(encoding.encoding[0], [0.0, 1.0, 0.0, 1.0])
    assert encoding.encoding[1, 0] == pytest.approx(math.sin(1.0))
    assert encoding.encoding[1, 1] == pytest.approx(math.cos(1.0))
    assert encoding.encoding[1, 2] == pytest.approx(math.sin(0.01))
    x = Tensor(np.zeros((2, 3, 4)), requires_grad=True)
    output = encoding(x)
    assert output.shape == (2, 3, 4)
    output.sum().backward()
    assert np.allclose(x.grad, 1.0)


def test_positional_encoding_rejects_long_sequences():
    encoding = PositionalEncoding(4, 8)
    with pytest.raises(ValueError):
        encoding(Tensor(np.zeros((1, 5, 8))))
    with pytest.raises(ValueError):
        encoding(Tensor(np.zeros((1, 2, 4))))


def test_positionwise_feed_forward_shape_and_parameters():
    layer = PositionwiseFeedForward(8, 32, activation="gelu", seed=0)
    output = layer(Tensor(np.random.default_rng(0).normal(size=(2, 5, 8))))
    assert output.shape == (2, 5, 8)
    assert layer.n_parameters == 8 * 32 + 32 + 32 * 8 + 8
    with pytest.raises(ValueError):
        PositionwiseFeedForward(8, 32, activation="sigmoid")


def test_transformer_encoder_block_shape_and_causal_mask():
    rng = np.random.default_rng(1)
    model = TransformerEncoderBlock(8, 2, d_ff=16, seed=0)
    x_values = rng.normal(size=(2, 4, 8))
    assert model(Tensor(x_values)).shape == (2, 4, 8)

    mask = np.triu(np.ones((4, 4)), k=1) * -1e9
    changed = x_values.copy()
    changed[:, 3, :] += 5.0
    first = model(Tensor(x_values), mask=mask).data
    second = model(Tensor(changed), mask=mask).data
    assert np.allclose(first[:, :3], second[:, :3])
    assert not np.allclose(first[:, 3], second[:, 3])


def test_transformer_encoder_block_gradients_are_finite():
    model = TransformerEncoderBlock(8, 2, d_ff=16, seed=0)
    x = Tensor(np.random.default_rng(2).normal(size=(2, 3, 8)), requires_grad=True)
    (model(x) ** 2).sum().backward()
    assert np.all(np.isfinite(x.grad))
    for _, parameter in model.named_parameters():
        assert parameter.grad is not None
        assert np.all(np.isfinite(parameter.grad))


def test_transformer_encoder_stack():
    model = TransformerEncoder(2, 8, 2, d_ff=16, seed=0)
    output = model(Tensor(np.zeros((1, 3, 8))))
    assert output.shape == (1, 3, 8)
    assert model.n_parameters > 0
    with pytest.raises(ValueError):
        TransformerEncoder(0, 8, 2)


def test_transformer_block_rejects_bad_head_count():
    with pytest.raises(ValueError):
        TransformerEncoderBlock(7, 2)


def test_cross_attention_and_decoder_shapes():
    from research_workbench.neural_networks import TransformerDecoder, TransformerDecoderBlock

    rng = np.random.default_rng(7)
    memory = Tensor(rng.normal(size=(2, 5, 8)))
    x_values = rng.normal(size=(2, 4, 8))
    block = TransformerDecoderBlock(8, 2, d_ff=16, seed=0)
    output = block(Tensor(x_values), memory)
    assert output.shape == (2, 4, 8)
    decoder = TransformerDecoder(2, 8, 2, d_ff=16, seed=0)
    assert decoder(Tensor(x_values), memory).shape == (2, 4, 8)


def test_decoder_causal_mask_and_memory_dependence():
    from research_workbench.neural_networks import TransformerDecoderBlock

    rng = np.random.default_rng(8)
    memory = Tensor(rng.normal(size=(2, 5, 8)))
    changed_memory = Tensor(memory.data + 2.0)
    x_values = rng.normal(size=(2, 4, 8))
    changed_x = x_values.copy()
    changed_x[:, 3, :] += 5.0
    mask = np.triu(np.ones((4, 4)), k=1) * -1e9
    block = TransformerDecoderBlock(8, 2, d_ff=16, seed=0)
    first = block(Tensor(x_values), memory, self_mask=mask).data
    second = block(Tensor(changed_x), memory, self_mask=mask).data
    assert np.allclose(first[:, :3], second[:, :3])
    assert not np.allclose(first[:, 3], second[:, 3])

    direct = block(Tensor(np.zeros((2, 4, 8))), memory).data
    changed = block(Tensor(np.zeros((2, 4, 8))), changed_memory).data
    assert not np.allclose(direct, changed)


def test_decoder_gradients_are_finite():
    from research_workbench.neural_networks import TransformerDecoder

    rng = np.random.default_rng(9)
    decoder = TransformerDecoder(2, 8, 2, d_ff=16, seed=0)
    x = Tensor(rng.normal(size=(2, 3, 8)), requires_grad=True)
    memory = Tensor(rng.normal(size=(2, 4, 8)))
    (decoder(x, memory) ** 2).sum().backward()
    assert np.all(np.isfinite(x.grad))
    for _, parameter in decoder.named_parameters():
        assert parameter.grad is not None
        assert np.all(np.isfinite(parameter.grad))
