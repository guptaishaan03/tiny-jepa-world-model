"""v7: masked prediction.

Pins the properties the v7 claims rest on:
  * the mask is ONE contiguous block of 3-6 frames per clip;
  * NO LEAK: the sequence model's input at a hidden position does not
    depend on that frame's embedding at all (change the hidden frames'
    embeddings arbitrarily -- the input at those positions is
    bit-identical), and visible positions carry exactly z + pos;
  * the mask token is what sits at hidden positions;
  * shapes through the masked predictor, the loss, the single-frame
    masked-surprise exam and the frozen-note reader.
"""

import numpy as np
import torch

from src.masked import (FrozenNote, MaskedJEPA, masked_jepa_loss,
                        sample_block_masks, train_fresh_predictor)
from src.model import EMB_DIM, Encoder, Predictor


def test_block_masks_are_single_contiguous_blocks():
    gen = torch.Generator().manual_seed(0)
    mask = sample_block_masks(256, 16, generator=gen)
    assert mask.shape == (256, 16) and mask.dtype == torch.bool
    for row in mask:
        idx = row.nonzero().flatten()
        assert 3 <= len(idx) <= 6
        # Contiguous: indices are exactly start..start+len-1.
        assert torch.equal(idx, torch.arange(idx[0], idx[0] + len(idx)))


def test_block_masks_deterministic_given_generator_seed():
    m1 = sample_block_masks(32, 16,
                            generator=torch.Generator().manual_seed(7))
    m2 = sample_block_masks(32, 16,
                            generator=torch.Generator().manual_seed(7))
    assert torch.equal(m1, m2)


def test_masked_inputs_never_leak_hidden_embeddings():
    torch.manual_seed(0)
    model = MaskedJEPA()
    model.eval()
    z = torch.randn(4, 16, EMB_DIM)
    mask = torch.zeros(4, 16, dtype=torch.bool)
    mask[:, 5:9] = True
    inputs_a = model.masked_inputs(z, mask)
    # Corrupt the hidden frames' embeddings beyond recognition.
    z_evil = z.clone()
    z_evil[mask] = 1000.0
    inputs_b = model.masked_inputs(z_evil, mask)
    # Hidden positions: bit-identical (the embeddings never entered).
    assert torch.equal(inputs_a[mask], inputs_b[mask])
    # Visible positions: untouched by the corruption, equal z + pos.
    assert torch.equal(inputs_a[~mask], inputs_b[~mask])
    pos = model.pos_embedding.weight
    expect_visible = (z + pos)[~mask]
    assert torch.allclose(inputs_a[~mask], expect_visible)
    # Hidden positions carry exactly mask_token + pos.
    expect_hidden = (model.mask_token + pos).unsqueeze(0).expand_as(z)[mask]
    assert torch.allclose(inputs_a[mask], expect_hidden)


def test_masked_predictor_shapes_and_loss():
    torch.manual_seed(0)
    model = MaskedJEPA()
    z = torch.randn(3, 16, EMB_DIM)
    mask = sample_block_masks(3, 16,
                              generator=torch.Generator().manual_seed(1))
    assert model.predict_masked(z, mask).shape == (3, 16, EMB_DIM)
    frames = torch.rand(4, 16, 1, 32, 32)
    total, pred, var = masked_jepa_loss(
        model, frames, generator=torch.Generator().manual_seed(2))
    assert torch.isfinite(total) and torch.isfinite(pred)
    total.backward()
    # Gradient reaches the encoder (through the visible positions).
    grad = model.encoder.head[-2].weight.grad
    assert grad is not None and grad.abs().sum() > 0


def test_masked_surprise_shapes():
    torch.manual_seed(0)
    model = MaskedJEPA()
    frames = torch.rand(3, 16, 1, 32, 32)
    per = model.masked_surprise_per_frame(frames)
    assert per.shape == (3, 16)
    assert model.surprise(frames).shape == (3,)
    assert model.surprise_max(frames).shape == (3,)
    assert torch.allclose(model.surprise(frames), per.mean(dim=-1))


def test_frozen_note_reader_shapes_and_encoder_stays_frozen():
    torch.manual_seed(0)
    encoder = Encoder()
    frames = torch.rand(16, 16, 1, 32, 32)
    before = {k: v.clone() for k, v in encoder.state_dict().items()}
    predictor, info = train_fresh_predictor(encoder, frames, epochs=2)
    assert isinstance(predictor, Predictor) and predictor.context == 2
    assert info["final_pred_loss"] > 0
    # The encoder was not trained: weights bit-identical, no grads req.
    for k, v in encoder.state_dict().items():
        assert torch.equal(before[k], v)
    assert not any(p.requires_grad for p in encoder.parameters())
    note = FrozenNote(encoder, predictor)
    assert note.surprise(frames[:4]).shape == (4,)
    z = note.encode_sequence(frames[:4])
    roll, tf = note.rollout_errors(z, 8)
    assert roll.shape == tf.shape == (4, 7, 8)
