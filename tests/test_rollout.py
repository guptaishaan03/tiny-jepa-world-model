"""v3 rollout tests: shapes, horizon accounting, exactness under a perfect
predictor, and the no-peeking property (rollout must not consume true
future frames)."""

import numpy as np
import torch
import torch.nn as nn

from src.model import EMB_DIM, JEPA

D = EMB_DIM


class _CopyLast(nn.Module):
    """Predictor stub: next embedding = last embedding of the window."""

    def forward(self, ctx):
        return ctx[..., -D:]


class _LinearMotion(nn.Module):
    """Predictor stub: perfect extrapolation for constant-velocity motion,
    next = last + (last - previous). Exact for a linear embedding path."""

    def forward(self, ctx):
        prev, last = ctx[..., :D], ctx[..., D:]
        return last + (last - prev)


def _model_with(stub, context=2):
    torch.manual_seed(0)
    m = JEPA(context=context)
    m.predictor.net = stub
    m.eval()
    return m


def test_rollout_shapes_and_start_accounting():
    torch.manual_seed(0)
    m = JEPA(context=2)
    m.eval()
    z = torch.randn(3, 16, D)
    preds = m.rollout(z, max_horizon=8)
    # 7 shared starts: last-context indices 1..7 (targets up to frame 15).
    assert preds.shape == (3, 7, 8, D)
    preds4 = m.rollout(z, max_horizon=4)
    assert preds4.shape == (3, 11, 4, D)  # starts 1..11 for horizon 4
    # The first 4 horizons of the 8-step rollout use the same starts'
    # prefixes only for the shared starts; horizon-1 predictions from the
    # same start must agree between the two calls.
    p_short = m.rollout(z, max_horizon=4, start_indices=[3])
    p_long = m.rollout(z, max_horizon=8, start_indices=[3])
    assert torch.allclose(p_short[:, :, 0], p_long[:, :, 0])


def test_rollout_rejects_horizon_beyond_clip():
    m = JEPA(context=2)
    z = torch.randn(2, 16, D)
    try:
        m.rollout(z, max_horizon=15)
    except ValueError:
        return
    raise AssertionError("rollout past the clip end must raise")


def test_rollout_with_copy_last_predictor():
    m = _model_with(_CopyLast())
    # Constant embedding path: copy-last is a perfect predictor, so the
    # rollout must stay exactly on the path at every horizon.
    z = torch.randn(2, 1, D).repeat(1, 16, 1)
    preds = m.rollout(z, max_horizon=8)
    assert torch.allclose(preds, z[:, :1].unsqueeze(2).expand_as(preds))
    roll_err, _ = m.rollout_errors(z, max_horizon=8)
    assert torch.allclose(roll_err, torch.zeros_like(roll_err))


def test_rollout_with_perfect_linear_predictor_stays_exact():
    m = _model_with(_LinearMotion())
    # Constant-velocity embedding path z_t = a + t * v: the linear-motion
    # predictor is exact, and recursion must not drift it.
    a = torch.randn(2, 1, D)
    v = torch.randn(2, 1, D)
    steps = torch.arange(16, dtype=torch.float32).view(1, 16, 1)
    z = a + steps * v
    roll_err, tf_err = m.rollout_errors(z, max_horizon=8)
    assert torch.allclose(roll_err, torch.zeros_like(roll_err), atol=1e-5)
    assert torch.allclose(tf_err, torch.zeros_like(tf_err), atol=1e-5)


def test_rollout_does_not_peek_at_future_frames():
    torch.manual_seed(0)
    m = JEPA(context=2)
    m.eval()
    z = torch.randn(2, 16, D)
    start = 5
    p1 = m.rollout(z, max_horizon=8, start_indices=[start])
    # Corrupt every embedding AFTER the start's context window.
    z2 = z.clone()
    z2[:, start + 1:] = torch.randn_like(z2[:, start + 1:]) * 100
    p2 = m.rollout(z2, max_horizon=8, start_indices=[start])
    assert torch.allclose(p1, p2)
    # Sanity: corrupting a CONTEXT frame must change the rollout (the test
    # above would also pass if rollout ignored its inputs entirely).
    z3 = z.clone()
    z3[:, start] += 10.0
    p3 = m.rollout(z3, max_horizon=8, start_indices=[start])
    assert not torch.allclose(p1, p3)


def test_rollout_from_frames_ignores_corrupted_future_frames():
    from src.data import make_sequences
    torch.manual_seed(0)
    m = JEPA(context=2)
    m.eval()
    frames_np, _ = make_sequences("possible", 2, seed=42)
    frames = torch.from_numpy(frames_np)
    start = 4
    z = m.encode_sequence(frames)
    p1 = m.rollout(z, max_horizon=8, start_indices=[start])
    frames2 = frames.clone()
    frames2[:, start + 1:] = torch.rand_like(frames2[:, start + 1:])
    z2 = m.encode_sequence(frames2)
    p2 = m.rollout(z2, max_horizon=8, start_indices=[start])
    assert torch.allclose(p1, p2)


def test_rollout_horizon1_matches_one_step_surprise():
    # A 1-step rollout from every valid start IS the v2 one-step surprise:
    # same predictions, averaged the same way.
    from src.data import make_sequences
    torch.manual_seed(0)
    m = JEPA(context=2)
    m.eval()
    frames_np, _ = make_sequences("possible", 4, seed=7)
    frames = torch.from_numpy(frames_np)
    z = m.encode_sequence(frames)
    roll_err, tf_err = m.rollout_errors(
        z, 1, start_indices=list(range(1, 15)))
    per_clip = roll_err.mean(dim=1)[:, 0].numpy()
    assert np.allclose(per_clip, m.surprise(frames).numpy(), atol=1e-6)
    # Teacher-forced at horizon 1 is the same computation by definition.
    assert torch.allclose(roll_err, tf_err)
