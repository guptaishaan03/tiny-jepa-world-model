"""v2: two-frame (velocity-aware) context.

The claim under test: with context=2 the predictor receives the
concatenation [z_{t-1}, z_t], so the *difference* between two consecutive
positions -- velocity -- is observable to it, and a mid-air reversal
(which flips the sign of the frame-to-frame displacement) becomes in
principle predictable/detectable. With context=1 (v1) it is not.
"""

import numpy as np
import torch

from src.data import simulate_impossible
from src.model import JEPA, context_windows, count_parameters, jepa_loss


def _frames(b=4, t=6):
    torch.manual_seed(0)
    return torch.rand(b, t, 1, 32, 32)


def test_context_windows_shapes():
    z = torch.randn(3, 10, 64)
    w1 = context_windows(z, 1)
    assert w1.shape == (3, 9, 64)
    assert torch.equal(w1[:, :, :], z[:, :-1])
    w2 = context_windows(z, 2)
    assert w2.shape == (3, 8, 128)
    # Window j is exactly [z_j, z_{j+1}] concatenated.
    assert torch.equal(w2[0, 0], torch.cat([z[0, 0], z[0, 1]]))
    assert torch.equal(w2[2, 5], torch.cat([z[2, 5], z[2, 6]]))


def test_v2_predictor_takes_two_embeddings():
    model = JEPA(context=2)
    assert model.context == 2
    z_pair = torch.rand(5, 128)
    assert model.predict_next(z_pair).shape == (5, 64)
    # Encoder is unchanged from v1: still per-frame, 64-d.
    assert model.encode(torch.rand(5, 1, 32, 32)).shape == (5, 64)


def test_v2_surprise_counts_only_predicted_frames():
    model = JEPA(context=2)
    per = model.surprise_per_transition(_frames(b=4, t=16))
    # 16 frames, first 2 are context: 14 predictions (v1: 15).
    assert per.shape == (4, 14)
    assert model.surprise(_frames(b=4, t=16)).shape == (4,)
    v1 = JEPA(context=1)
    assert v1.surprise_per_transition(_frames(b=4, t=16)).shape == (4, 15)


def test_v2_loss_is_finite_and_backpropagates():
    model = JEPA(context=2)
    loss, pred_loss, var_loss = jepa_loss(model, _frames())
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_v2_param_count_still_tiny():
    n1 = count_parameters(JEPA(context=1))
    n2 = count_parameters(JEPA(context=2))
    # Only the predictor's first layer grows (input 64 -> 128).
    assert n2 > n1
    assert n2 - n1 == 64 * 128
    assert n2 < 2_000_000


def test_reversal_flips_frame_to_frame_displacement():
    """The data-level fact v2 exploits: at a reversal, the displacement
    OUT of the event frame has the opposite x-sign to the displacement
    INTO it -- visible only if you look at (at least) two frames."""
    for seed in range(10):
        rng = np.random.default_rng(seed)
        states, _visible, event = simulate_impossible(rng, "reversal")
        d_in = states[event, :2] - states[event - 1, :2]
        d_out = states[event + 1, :2] - states[event, :2]
        assert d_in[0] * d_out[0] < 0


def test_v2_training_loss_goes_down_on_tiny_run():
    from src.data import make_sequences
    frames_np, _ = make_sequences("possible", 32, seed=42)
    frames = torch.from_numpy(frames_np)
    model = JEPA(context=2)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    losses = []
    for _ in range(15):
        loss, _, _ = jepa_loss(model, frames)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]
