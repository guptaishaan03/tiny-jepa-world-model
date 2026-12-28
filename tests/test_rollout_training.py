"""v4 rollout-training tests: the multi-step loss is finite and decreases
on a tiny run, gradients flow to the predictor (and encoder), rollout
targets are stop-gradient, and the K-step unroll accounting is exact."""

import torch
import torch.nn as nn

from src.data import make_sequences
from src.model import EMB_DIM, JEPA, jepa_rollout_loss, rollout_step_errors

D = EMB_DIM


def _frames(n=8, seed=11):
    frames_np, _ = make_sequences("possible", n, seed=seed)
    return torch.from_numpy(frames_np)


def test_rollout_loss_is_finite_and_decomposes():
    torch.manual_seed(0)
    m = JEPA(context=2)
    total, pred_loss, roll_loss, var_loss = jepa_rollout_loss(
        m, _frames(), rollout_steps=8)
    for v in (total, pred_loss, roll_loss, var_loss):
        assert torch.isfinite(v)
    # total = pred + 1.0 * rollout + 1.0 * var, by construction.
    assert torch.allclose(total, pred_loss + roll_loss + var_loss)


def test_rollout_unroll_shapes_and_start_accounting():
    torch.manual_seed(0)
    m = JEPA(context=2)
    z = torch.randn(3, 16, D)
    errors = rollout_step_errors(m, z, rollout_steps=8)
    assert len(errors) == 8
    # Starts 1..7 (T - K - context + 1 = 7): the v3 drift-protocol starts.
    for e in errors:
        assert e.shape == (3, 7)
    errors4 = rollout_step_errors(m, z, rollout_steps=4)
    assert len(errors4) == 4
    for e in errors4:
        assert e.shape == (3, 11)  # starts 1..11
    # Step h of a K=4 unroll from the same start must equal step h of the
    # K=8 unroll restricted to the shared starts (same recursion).
    m.eval()
    with torch.no_grad():
        e8 = rollout_step_errors(m, z, rollout_steps=8)
        e4 = rollout_step_errors(m, z, rollout_steps=4)
    # starts of K=8 (1..7) are the first 7 starts of K=4 (1..11).
    for h in range(4):
        assert torch.allclose(e4[h][:, :7], e8[h])


def test_rollout_unroll_rejects_too_many_steps():
    m = JEPA(context=2)
    z = torch.randn(2, 16, D)
    try:
        rollout_step_errors(m, z, rollout_steps=15)
    except ValueError:
        return
    raise AssertionError("K with context + K > T must raise")


class _ZeroPredictor(nn.Module):
    """Predictor stub whose output does not depend on its input at all."""

    def forward(self, ctx):
        return torch.zeros(*ctx.shape[:-1], D)


def test_rollout_targets_are_stop_gradient():
    # With a predictor whose output ignores its input, the ONLY way
    # gradient could reach z is through the targets. Targets are
    # detached, so z must receive NO gradient from the rollout errors.
    torch.manual_seed(0)
    m = JEPA(context=2)
    m.predictor.net = _ZeroPredictor()
    z = torch.randn(2, 16, D, requires_grad=True)
    loss = torch.stack(
        [e.mean() for e in rollout_step_errors(m, z, 4)]).mean()
    if not loss.requires_grad:
        return  # no gradient path to z exists at all -- targets detached
    loss.backward()
    assert z.grad is None or torch.all(z.grad == 0)


def test_rollout_loss_gradients_flow_to_predictor_and_encoder():
    torch.manual_seed(0)
    m = JEPA(context=2)
    total, _, _, _ = jepa_rollout_loss(m, _frames(), rollout_steps=8)
    total.backward()
    pred_grads = [p.grad for p in m.predictor.parameters()]
    enc_grads = [p.grad for p in m.encoder.parameters()]
    assert all(g is not None for g in pred_grads + enc_grads)
    assert any(float(g.abs().sum()) > 0 for g in pred_grads)
    assert any(float(g.abs().sum()) > 0 for g in enc_grads)


def test_rollout_loss_decreases_on_tiny_run():
    # Mirrors src.train's v4 path, including its gradient clipping
    # (norm 1.0): unclipped, the unrolled gradients can spike and the
    # loss explodes -- that instability is documented in REPORT §10.
    torch.manual_seed(0)
    m = JEPA(context=2)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    frames = _frames(n=16, seed=13)
    losses = []
    for _ in range(40):
        total, _, _, _ = jepa_rollout_loss(m, frames, rollout_steps=8)
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(float(total.detach()))
    assert all(torch.isfinite(torch.tensor(losses)))
    first = sum(losses[:5]) / 5
    last = sum(losses[-5:]) / 5
    assert last < first, f"loss did not decrease: {first:.4f} -> {last:.4f}"
