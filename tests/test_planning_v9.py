"""v9: planning-grade training and the MPC control loop (S18).

The claims under test:
  * the K-step rollout that v9 trains on feeds the predictor its
    OWN predictions past step 1 -- true future embeddings are
    targets, never inputs (corrupting every true embedding past
    the last context window changes nothing; the step-2
    prediction is provably built from the step-1 prediction, not
    from the true next embedding);
  * the action fed at rollout step h from start s is the clip's
    true a_{s+h} (recorded at the predictor's door);
  * the v9 loss with the pre-registered configuration (K=10,
    weight 1.0) is finite and backpropagates, and the training
    module's constants ARE the pre-registered ones;
  * MPC executes exactly ONE action, then re-observes: the
    planner is re-asked once per step with a shrinking horizon,
    and the frames it is shown at step t are renders of the TRUE
    states the executed actions actually produced -- never the
    initial frames, never imagined ones;
  * a tiny end-to-end v9 training run writes a loadable
    checkpoint and a complete log.
"""

import numpy as np
import torch

from src.action_model import (ActionJEPA, action_jepa_rollout_loss,
                              action_rollout_predictions)
from src.data import _initial_state, _step, render
from src.interactive import (N_ACTIONS, execute_actions,
                             step_with_action)
from src.planner import fit_position_probe, run_mpc_episode
from src.train_v9 import (GRAD_CLIP_NORM, ROLLOUT_STEPS,
                          ROLLOUT_WEIGHT, train_v9)


def _z_actions(b=3, t=16):
    torch.manual_seed(0)
    z = torch.randn(b, t, 64)
    actions = torch.tensor(
        [[(tt + bb) % N_ACTIONS for tt in range(t)] for bb in range(b)])
    return z, actions


# -- the rollout loss: self-feeding, aligned actions ---------------------

def test_rollout_predictions_never_read_true_future_embeddings():
    # For K=10 on 16-frame clips the starts are s = 1..5 and every
    # context window ends at frame <= 5. Corrupting ALL true
    # embeddings from frame 6 on must change NOTHING: past the
    # context window the rollout runs on its own predictions --
    # true future embeddings appear only as loss targets.
    torch.manual_seed(0)
    model = ActionJEPA(use_action=True)
    model.eval()
    z, actions = _z_actions()
    with torch.no_grad():
        preds = action_rollout_predictions(model, z, actions, 10)
        z_corrupt = z.clone()
        z_corrupt[:, 6:] = torch.randn_like(z_corrupt[:, 6:]) * 10
        preds_corrupt = action_rollout_predictions(
            model, z_corrupt, actions, 10)
    assert torch.allclose(preds, preds_corrupt, atol=1e-7)
    # Sanity that the pin is not vacuous: corrupting a frame that
    # IS inside a context window (frame 3) does change predictions.
    with torch.no_grad():
        z_in = z.clone()
        z_in[:, 3] = torch.randn_like(z_in[:, 3]) * 10
        preds_in = action_rollout_predictions(model, z_in, actions, 10)
    assert not torch.allclose(preds, preds_in, atol=1e-5)


def test_rollout_step2_is_built_from_step1_prediction_not_truth():
    # Start s = 1 (first start): the step-2 prediction's window is
    # [z_1, pred_step1] -- the model's own step-1 output -- fed
    # with action a_2. It is NOT [z_1, z_2] (teacher forcing).
    torch.manual_seed(0)
    model = ActionJEPA(use_action=True)
    model.eval()
    z, actions = _z_actions()
    with torch.no_grad():
        preds = action_rollout_predictions(model, z, actions, 10)
        window = torch.cat([z[:, 1], preds[:, 0, 0]], dim=-1)
        expected = model.predict_next(window, actions[:, 2])
        teacher = model.predict_next(
            torch.cat([z[:, 1], z[:, 2]], dim=-1), actions[:, 2])
    assert torch.allclose(preds[:, 0, 1], expected, atol=1e-6)
    assert not torch.allclose(preds[:, 0, 1], teacher, atol=1e-5)


def test_rollout_feeds_the_clips_true_action_at_each_step():
    # Record the action indices at the predictor's door: at
    # rollout step h the batched actions must be, per start s,
    # exactly the clip's a_{s+h}.
    torch.manual_seed(0)
    model = ActionJEPA(use_action=True)
    model.eval()
    z, actions = _z_actions()
    recorded = []
    orig = model.predict_next

    def recording(ctx, acts=None):
        recorded.append(acts.clone())
        return orig(ctx, acts)

    model.predict_next = recording
    with torch.no_grad():
        action_rollout_predictions(model, z, actions, 10)
    model.predict_next = orig
    starts = list(range(1, 16 - 10))
    assert len(recorded) == 10
    for h in range(10):
        expected = torch.stack(
            [actions[:, i + h] for i in starts], dim=1).reshape(-1)
        assert torch.equal(recorded[h], expected)


def test_v9_loss_finite_backpropagates_and_config_is_preregistered():
    assert (ROLLOUT_STEPS, ROLLOUT_WEIGHT, GRAD_CLIP_NORM) == (10, 1.0, 1.0)
    torch.manual_seed(0)
    model = ActionJEPA(use_action=True)
    frames = torch.rand(4, 16, 1, 32, 32)
    actions = torch.randint(0, N_ACTIONS, (4, 16))
    total, pred_loss, roll_loss, _ = action_jepa_rollout_loss(
        model, frames, actions, rollout_steps=ROLLOUT_STEPS,
        rollout_weight=ROLLOUT_WEIGHT)
    assert torch.isfinite(total) and torch.isfinite(roll_loss)
    total.backward()
    assert any(p.grad is not None for p in model.parameters())


# -- MPC: one action, then look again -------------------------------------

def test_mpc_executes_one_action_then_reobserves_true_frames():
    torch.manual_seed(0)
    model = ActionJEPA(use_action=True)
    model.eval()
    predict, _ = fit_position_probe(model, n_clips=16)
    rng = np.random.default_rng(7)
    state0 = _initial_state(rng)
    state1 = _step(state0, bounce=True)
    goal = np.array([10.0, 20.0])
    horizon = 4

    seen = []

    def candidates_fn(t, remaining):
        seen.append((t, remaining))
        c = np.zeros((8, remaining), dtype=np.int64)
        c[0, :] = 2  # one all-push-right candidate among no-ops
        return c

    calls = []
    orig_encode = model.encode_sequence

    def recording(frames):
        calls.append(frames.clone())
        return orig_encode(frames)

    model.encode_sequence = recording
    final, executed = run_mpc_episode(
        model, predict, state0, state1, goal, candidates_fn,
        horizon=horizon)
    model.encode_sequence = orig_encode

    # Re-asked once per step, with the horizon shrinking by one.
    assert seen == [(0, 4), (1, 3), (2, 2), (3, 1)]
    assert len(executed) == horizon
    assert len(calls) == horizon
    # The true trajectory the executed actions actually produced:
    traj = [state0, state1]
    for a in executed:
        traj.append(step_with_action(traj[-1], int(a)))
    assert np.allclose(final, traj[-1])
    assert np.allclose(final, execute_actions(state1, executed))
    # At step t the planner was shown renders of the TRUE window
    # (traj[t], traj[t+1]) -- fresh observations, not the opening
    # frames and not imagined states.
    for t in range(horizon):
        want = render(np.stack([traj[t], traj[t + 1]]))
        assert np.allclose(calls[t][0].numpy(), want)


# -- end-to-end tiny run ----------------------------------------------------

def test_train_v9_tiny_run_writes_loadable_checkpoint(tmp_path):
    log = train_v9(epochs=2, n_train=32, out_dir=tmp_path)
    assert log["rollout_steps"] == 10
    assert log["rollout_weight"] == 1.0
    assert log["grad_clip_norm"] == 1.0
    assert len(log["history"]) == 2
    assert all(np.isfinite(e["loss"]) for e in log["history"])
    ckpt = torch.load(tmp_path / "model.pt", weights_only=False)
    assert ckpt["variant"] == "v9" and ckpt["use_action"] is True
    model = ActionJEPA(use_action=True)
    model.load_state_dict(ckpt["state_dict"])
