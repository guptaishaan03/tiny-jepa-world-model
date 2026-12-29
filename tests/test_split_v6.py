"""v6 split-note tests: split shapes and accounting, the structural
guarantee (the steady rollout loss has NO gradient path to the sharp
head or the sharp predictor), half/full consistency identities, a
tiny training run whose loss must fall, and the pre-registered
decision rule applied to fabricated numbers."""

import numpy as np
import torch

from src.data import make_sequences
from src.evaluate_v6 import PREREGISTRATION, check_decision_rule
from src.model import (EMB_DIM, JEPA, SplitJEPA, count_parameters,
                       split_jepa_loss, split_losses)

H = EMB_DIM // 2


def _frames(n=8, seed=11):
    frames_np, _ = make_sequences("possible", n, seed=seed)
    return torch.from_numpy(frames_np)


def _grad_sum(params):
    return sum(float(p.grad.abs().sum()) for p in params
               if p.grad is not None)


def _all_grads_none_or_zero(params):
    return all(p.grad is None or torch.all(p.grad == 0) for p in params)


# ------------------------------------------------------------ shapes

def test_split_shapes_and_accounting():
    torch.manual_seed(0)
    m = SplitJEPA(context=2)
    frames = _frames(n=3)
    z = m.encode_sequence(frames)
    assert z.shape == (3, 16, EMB_DIM)
    zs, zt = m.split_z(z)
    assert zs.shape == zt.shape == (3, 16, H)
    # Each predictor sees context * half_dim inputs and returns half_dim.
    ctx = torch.randn(5, 2 * H)
    assert m.predict_half(ctx, "sharp").shape == (5, H)
    assert m.predict_half(ctx, "steady").shape == (5, H)
    # Full prediction from a full context window is 64-d.
    assert m.predict_next_full(torch.randn(5, 2 * EMB_DIM)).shape == (5, EMB_DIM)
    # The encoder's two heads together cost exactly the v2 head's
    # parameters: the split reorganises capacity, it does not add any
    # in the encoder. The predictors cost more (two 128-wide MLPs on
    # 32-d halves vs one on 64-d) -- pinned so the report's parameter
    # accounting cannot drift from the code.
    v2 = JEPA(context=2)
    assert count_parameters(m.encoder) == count_parameters(v2.encoder)
    assert count_parameters(m) == 220_800
    assert count_parameters(v2) == 204_160


def test_split_surprise_is_mean_of_half_surprises():
    # Full-64 MSE over 64 dims = the average of the two 32-d half
    # MSEs. The combined exam must therefore be exactly the mean of
    # the two half exams' per-transition errors.
    torch.manual_seed(0)
    m = SplitJEPA(context=2)
    m.eval()
    frames = _frames(n=4)
    full = m.surprise(frames)
    sharp = m.half_view("sharp").surprise(frames)
    steady = m.half_view("steady").surprise(frames)
    assert torch.allclose(full, (sharp + steady) / 2, atol=1e-6)


def test_half_rollout_h1_equals_half_onestep_surprise():
    # A rollout of length 1 IS one-step prediction from true context:
    # the steady exam's h=1 numbers must rest on the same quantity as
    # a half's one-step surprise (the v3 cross-check, per half).
    torch.manual_seed(0)
    m = SplitJEPA(context=2)
    m.eval()
    frames = _frames(n=4)
    for half in ("sharp", "steady"):
        view = m.half_view(half)
        z = view.encode_sequence(frames)
        r1, _ = view.rollout_errors(
            z, 1, start_indices=list(range(1, z.shape[1] - 1)))
        per_clip = r1.mean(dim=1).numpy()[:, 0]
        surprise = view.surprise(frames).numpy()
        assert np.abs(per_clip - surprise).max() < 1e-5


# ------------------------------------------- gradient isolation (v6)

def test_rollout_loss_has_no_gradient_path_to_sharp():
    # THE v6 structural guarantee: the steady rollout loss is computed
    # only from steady-half embeddings through the steady predictor,
    # so backpropagating it alone must leave the sharp predictor AND
    # the sharp encoder head with exactly zero (or no) gradient --
    # while the steady predictor, steady head and shared trunk do
    # receive gradient.
    torch.manual_seed(0)
    m = SplitJEPA(context=2)
    parts = split_losses(m, _frames(), rollout_steps=4,
                         rollout_weight=0.3)
    parts["rollout_loss_steady"].backward()
    assert _all_grads_none_or_zero(m.predictor_sharp.parameters())
    assert _all_grads_none_or_zero(m.encoder.head_sharp.parameters())
    assert _grad_sum(m.predictor_steady.parameters()) > 0
    assert _grad_sum(m.encoder.head_steady.parameters()) > 0
    # The shared trunk is the documented exception: it serves both
    # halves, so the rollout loss legitimately reaches it.
    assert _grad_sum(m.encoder.trunk.parameters()) > 0
    assert _grad_sum(m.encoder.conv.parameters()) > 0


def test_sharp_onestep_loss_has_no_path_to_steady_predictor():
    # Symmetric by construction: the sharp one-step loss touches only
    # the sharp half and the sharp predictor (plus the shared trunk).
    torch.manual_seed(0)
    m = SplitJEPA(context=2)
    parts = split_losses(m, _frames(), rollout_steps=4,
                         rollout_weight=0.3)
    parts["sharp_total"].backward()
    assert _all_grads_none_or_zero(m.predictor_steady.parameters())
    assert _all_grads_none_or_zero(m.encoder.head_steady.parameters())
    assert _grad_sum(m.predictor_sharp.parameters()) > 0


def test_split_loss_is_finite_and_decomposes():
    torch.manual_seed(0)
    m = SplitJEPA(context=2)
    total, parts = split_jepa_loss(m, _frames(), rollout_steps=4,
                                   rollout_weight=0.3)
    for v in parts.values():
        assert torch.isfinite(v)
    assert torch.allclose(
        parts["sharp_total"],
        parts["pred_loss_sharp"] + parts["var_loss_sharp"])
    assert torch.allclose(
        parts["steady_total"],
        parts["pred_loss_steady"] + 0.3 * parts["rollout_loss_steady"]
        + parts["var_loss_steady"])
    assert torch.allclose(total,
                          parts["sharp_total"] + parts["steady_total"])


def test_split_loss_decreases_on_tiny_run():
    # Mirrors src.train's v6 path, including gradient clipping
    # (norm 1.0) on the unrolled steady path, as in v4.
    torch.manual_seed(0)
    m = SplitJEPA(context=2)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    frames = _frames(n=16, seed=13)
    losses = []
    for _ in range(40):
        total, _ = split_jepa_loss(m, frames, rollout_steps=4,
                                   rollout_weight=0.3)
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(float(total.detach()))
    assert all(np.isfinite(losses))
    first = sum(losses[:5]) / 5
    last = sum(losses[-5:]) / 5
    assert last < first, f"loss did not decrease: {first:.4f} -> {last:.4f}"


# ------------------------------------------------ decision rule (S13)

def test_preregistration_is_the_declared_one():
    rule = PREREGISTRATION["decision_rule"]
    assert rule["sharp_reversal_min"] == 0.85
    assert rule["sharp_mean_auc_min"] == 0.975
    assert rule["steady_drift_h8_max"] == 0.65
    assert rule["steady_growth_max"] == 20.0
    design = PREREGISTRATION["design"]
    assert "K=4, weight 0.3" in design["steady_recipe"]


def test_decision_rule_verdicts():
    both = check_decision_rule({"mean_auc": 0.98, "reversal": 0.90},
                               {"drift_h1": 0.03, "drift_h8": 0.50})
    assert both["verdict"].startswith("beats the trade-off")
    assert both["sharp_side_ok"] and both["steady_side_ok"]

    sharp_only = check_decision_rule({"mean_auc": 0.98, "reversal": 0.90},
                                     {"drift_h1": 0.03, "drift_h8": 0.90})
    assert sharp_only["sharp_side_ok"] and not sharp_only["steady_side_ok"]
    assert "sharp side holds" in sharp_only["verdict"]

    steady_only = check_decision_rule({"mean_auc": 0.96, "reversal": 0.90},
                                      {"drift_h1": 0.03, "drift_h8": 0.50})
    assert steady_only["steady_side_ok"] and not steady_only["sharp_side_ok"]
    assert "steady side holds" in steady_only["verdict"]

    neither = check_decision_rule({"mean_auc": 0.96, "reversal": 0.80},
                                  {"drift_h1": 0.03, "drift_h8": 0.90})
    assert "neither side holds" in neither["verdict"]

    # Boundary values count as holding (the rule uses >= / <=).
    edge = check_decision_rule({"mean_auc": 0.975, "reversal": 0.85},
                               {"drift_h1": 0.0325, "drift_h8": 0.65})
    assert edge["sharp_side_ok"] and edge["steady_side_ok"]
    # Growth alone can fail the steady side even with h8 under the bar.
    growth_fail = check_decision_rule(
        {"mean_auc": 0.99, "reversal": 0.95},
        {"drift_h1": 0.02, "drift_h8": 0.60})
    assert not growth_fail["steady_side_ok"]
    assert not growth_fail["checks"]["steady_growth_ok"]
