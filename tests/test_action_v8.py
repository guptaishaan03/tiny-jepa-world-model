"""v8: the interactive world, the action-conditioned model, and the
planner (S17).

The claims under test:
  * an action changes the trajectory from the step it is applied,
    deterministically, and a push moves the ball CONTINUOUSLY (the
    position change it causes in one step is exactly the impulse
    added to the velocity -- never a teleport-style jump);
  * the action-blind control truly receives no action: its output
    is bit-identical whatever action indices it is handed, while
    the conditioned model's output does depend on the action;
  * the learned planner is a pure function of (model, probe,
    frames, goal, candidates): it is scored by recomputing its
    choice through an independent rollout written here, and its
    source is checked to contain no simulator call;
  * the position probe is fitted on the train split only (its fit
    info records the base, and the default base IS the train base);
  * the passive generators of src.data are untouched (pinned
    trajectory values);
  * the vectorised oracle step is the same physics as the scalar
    interactive step.
"""

import inspect

import numpy as np
import torch

from src.action_model import (ActionJEPA, action_jepa_loss,
                              action_rollout_predictions,
                              transition_actions)
from src.data import _initial_state, simulate_possible
from src.interactive import (ACTION_IMPULSES, IMPULSE, N_ACTIONS,
                             TRAIN_BASE, execute_actions,
                             make_interactive_sequences,
                             simulate_interactive, step_batch,
                             step_with_action)
import src.planner as planner
from src.planner import fit_position_probe, plan_learned


# -- the interactive world ----------------------------------------------

def test_action_changes_trajectory_deterministically():
    rng = np.random.default_rng(3)
    s0 = _initial_state(rng)
    actions = np.zeros(16, dtype=np.int64)
    states_a, _ = simulate_interactive(rng, actions=actions.copy(),
                                       state0=s0)
    states_b, _ = simulate_interactive(rng, actions=actions.copy(),
                                       state0=s0)
    assert np.array_equal(states_a, states_b)  # deterministic
    pushed = actions.copy()
    pushed[5] = 2  # push-right at state 5
    states_c, _ = simulate_interactive(rng, actions=pushed, state0=s0)
    # Identical up to and including state 5; different from state 6.
    assert np.array_equal(states_a[:6], states_c[:6])
    assert not np.allclose(states_a[6], states_c[6])
    assert states_c[6, 2] > states_a[6, 2]  # vx increased by the push


def test_push_moves_ball_continuously_not_a_teleport():
    # A state at the centre of the box with zero velocity: one step
    # with a push must move the position by EXACTLY the impulse in
    # the pushed axis (plus gravity's 0.35 in y for both), i.e. the
    # position change a push causes is impulse-sized, never the
    # >= 8 px discontinuity of this world's teleport trick.
    centre = np.array([16.0, 16.0, 0.0, 0.0])
    base = step_with_action(centre, 0)
    for a in range(1, N_ACTIONS):
        pushed = step_with_action(centre, a)
        delta = pushed[:2] - base[:2]
        assert np.allclose(delta, ACTION_IMPULSES[a])
        assert np.isclose(np.linalg.norm(delta), IMPULSE)


def test_step_batch_matches_scalar_step():
    rng = np.random.default_rng(11)
    states = np.stack([_initial_state(rng) for _ in range(64)])
    # Add some mid-flight states with larger velocities.
    states[:, 2:] += rng.uniform(-3, 3, size=(64, 2))
    actions = rng.integers(0, N_ACTIONS, size=64)
    batched = step_batch(states, actions)
    for i in range(64):
        scalar = step_with_action(states[i], int(actions[i]))
        assert np.allclose(batched[i], scalar)


def test_interactive_data_shapes_and_policy_coverage():
    frames, states_list, actions = make_interactive_sequences(
        24, seed=TRAIN_BASE)
    assert frames.shape == (24, 16, 1, 32, 32)
    assert frames.min() >= 0.0 and frames.max() <= 1.0
    assert actions.shape == (24, 16)
    assert actions.min() >= 0 and actions.max() < N_ACTIONS
    # Uniform random policy: over 384 draws every action appears.
    assert set(np.unique(actions)) == set(range(N_ACTIONS))
    assert all(s.shape == (16, 4) for s in states_list)


def test_passive_generator_untouched():
    # Pinned trajectory of the PASSIVE world (src.data) at seed 0:
    # v8 must not have changed the world v1-v7 measured.
    rng = np.random.default_rng(0)
    s = simulate_possible(rng)
    assert np.allclose(s[0], [18.739233746429086, 7.967653851402574,
                              -2.0197164946807433, -0.9669447289429418])
    assert np.allclose(s[15], [13.648835050637706, 26.231589150627507,
                               1.858139175106284, -3.268410849372494])


def test_execute_actions_applies_first_action_to_given_state():
    centre = np.array([16.0, 16.0, 0.0, 0.0])
    one = execute_actions(centre, [2])
    assert np.allclose(one, step_with_action(centre, 2))
    assert np.allclose(centre, [16.0, 16.0, 0.0, 0.0])  # not mutated


# -- the model ------------------------------------------------------------

def _ctx(b=5):
    torch.manual_seed(0)
    return torch.randn(b, 128)


def test_blind_control_truly_receives_no_action():
    torch.manual_seed(0)
    blind = ActionJEPA(use_action=False)
    ctx = _ctx()
    a1 = torch.zeros(5, dtype=torch.long)
    a2 = torch.tensor([1, 2, 3, 4, 0])
    out1 = blind.predict_next(ctx, a1)
    out2 = blind.predict_next(ctx, a2)
    out3 = blind.predict_next(ctx, None)
    assert torch.equal(out1, out2) and torch.equal(out1, out3)
    # Its first layer is narrower by exactly the one-hot width.
    cond = ActionJEPA(use_action=True)
    w_blind = blind.predictor.net[0].weight.shape[1]
    w_cond = cond.predictor.net[0].weight.shape[1]
    assert w_cond - w_blind == N_ACTIONS


def test_conditioned_model_output_depends_on_action():
    torch.manual_seed(0)
    model = ActionJEPA(use_action=True)
    ctx = _ctx()
    out1 = model.predict_next(ctx, torch.ones(5, dtype=torch.long))
    out2 = model.predict_next(ctx, torch.full((5,), 2, dtype=torch.long))
    assert not torch.allclose(out1, out2)


def test_transition_actions_alignment():
    actions = torch.arange(16).unsqueeze(0) % N_ACTIONS
    ta = transition_actions(actions, context=2)
    # Window j predicts frame j+2, governed by a_{j+1}: j = 0..13.
    assert ta.shape == (1, 14)
    assert torch.equal(ta[0], actions[0, 1:15])


def test_action_rollout_first_step_matches_one_step():
    torch.manual_seed(0)
    model = ActionJEPA(use_action=True)
    model.eval()
    z = torch.randn(3, 16, 64)
    actions = torch.randint(0, N_ACTIONS, (3, 16))
    with torch.no_grad():
        preds = action_rollout_predictions(model, z, actions, 4)
    assert preds.shape == (3, 11, 4, 64)  # starts 1..11 for K=4
    # Start s=1 (first start): first prediction = one-step from
    # [z_0, z_1] with action a_1.
    ctx = torch.cat([z[:, 0], z[:, 1]], dim=-1)
    direct = model.predict_next(ctx, actions[:, 1])
    # Same computation, different batch shape: float32 matmul
    # ordering noise only (measured max diff ~9e-8).
    assert torch.allclose(preds[:, 0, 0], direct, atol=1e-6)


def test_action_loss_is_finite_and_backpropagates():
    torch.manual_seed(0)
    model = ActionJEPA(use_action=True)
    frames = torch.rand(4, 16, 1, 32, 32)
    actions = torch.randint(0, N_ACTIONS, (4, 16))
    loss, pred_loss, var_loss = action_jepa_loss(model, frames, actions)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_tiny_training_run_reduces_loss():
    frames_np, _, actions_np = make_interactive_sequences(32, seed=123)
    frames = torch.from_numpy(frames_np)
    actions = torch.from_numpy(actions_np)
    torch.manual_seed(0)
    model = ActionJEPA(use_action=True)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    losses = []
    for _ in range(15):
        loss, _, _ = action_jepa_loss(model, frames, actions)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]


# -- the planner ----------------------------------------------------------

def test_probe_fit_records_train_base():
    torch.manual_seed(0)
    model = ActionJEPA(use_action=True)
    predict, info = fit_position_probe(model, n_clips=16)
    # The fit info records the base, and the default base is the
    # interactive TRAIN base -- the probe never fits on eval data.
    assert info["seed_base"] == TRAIN_BASE
    out = predict(np.zeros((3, 64), dtype=np.float32))
    assert out.shape == (3, 2) and np.isfinite(out).all()


def test_learned_planner_uses_no_simulator():
    # plan_learned's source must not reference any simulator entry
    # point: its only route to the future is the learned model.
    src = inspect.getsource(planner.plan_learned)
    for forbidden in ("step_with_action", "step_batch",
                      "execute_actions", "simulate", "_step",
                      "plan_oracle"):
        assert forbidden not in src, forbidden


def test_learned_planner_matches_independent_rollout():
    # Recompute the planner's choice with an independent rollout
    # written here from model.predict_next + the probe, and check
    # plan_learned returns exactly that candidate: the planner is a
    # pure function of (model, probe, frames, goal, candidates).
    torch.manual_seed(0)
    model = ActionJEPA(use_action=True)
    model.eval()
    predict, _ = fit_position_probe(model, n_clips=16)
    rng = np.random.default_rng(5)
    frames, _, _ = make_interactive_sequences(1, seed=999)
    frames2 = frames[0, :2]
    goal = np.array([10.0, 20.0])
    candidates = rng.integers(0, N_ACTIONS, size=(32, 10))

    chosen = plan_learned(model, predict, frames2, goal, candidates)

    with torch.no_grad():
        z = model.encode_sequence(
            torch.from_numpy(frames2).unsqueeze(0))[0]
        n, h_max = candidates.shape
        cur = torch.stack([z[0], z[1]]).unsqueeze(0).repeat(n, 1, 1)
        cand = torch.from_numpy(candidates)
        for h in range(h_max):
            nxt = model.predict_next(cur.reshape(n, 128), cand[:, h])
            cur = torch.cat([cur[:, 1:], nxt.unsqueeze(1)], dim=1)
        pos = predict(cur[:, -1].numpy())
    expected = candidates[int(np.argmin(
        np.linalg.norm(pos - goal, axis=1)))]
    assert np.array_equal(chosen, expected)
