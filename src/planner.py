"""v8: planning by random shooting in embedding space (S17.1).

The learned planner receives ONLY the first two frames of an
episode and a goal (a target square). It never receives a state,
and nothing in its code path touches the true simulator: it
encodes the two frames, rolls its learned predictor forward over
candidate action sequences, decodes the predicted final embedding
to a ball position with a linear probe, and returns the sequence
whose imagined ending lands closest to the goal centre. The
harness then executes that sequence in the real simulator.

The ORACLE planner runs the identical shooting procedure -- the
same candidate set, the same scoring rule -- but rolls the TRUE
simulator from the episode's true state. It is a labelled baseline
that lives in this module under its own name; the learned
planner's function cannot call it (pinned by a test).

The position probe is the S11 X-ray ridge probe (alpha = 1.0),
fitted on TRAIN-split embeddings only, separately per model: each
model's planner reads its own note.
"""

from __future__ import annotations

import numpy as np
import torch

from .action_model import ActionJEPA
from .data import render
from .interactive import (N_ACTIONS, TRAIN_BASE, execute_actions,
                          make_interactive_sequences, step_with_action)
from .xray import ridge_fit

HORIZON = 10            # H: actions chosen per plan (S17.1)
N_CANDIDATES = 256      # shooting candidates per episode (S17.1)
GOAL_HALF = 4.0         # target square half-side, px (8x8 zone)
GOAL_LO, GOAL_HI = 6.0, 26.0   # goal centre drawn U[6, 26]^2


def fit_position_probe(model: ActionJEPA, seed_base: int = TRAIN_BASE,
                       n_clips: int = 512):
    """Fit the ridge probe z -> (x, y) on a split's embeddings.

    The default (and the only base the evaluation passes) is the
    interactive TRAIN base: the probe is fitted on train-split
    embeddings only, never on validation/test/planning data.
    Returns (predict_fn, info) where info records the base and the
    number of (frame) samples used.
    """
    frames_np, states_list, _ = make_interactive_sequences(
        n_clips, seed=seed_base)
    frames = torch.from_numpy(frames_np)
    z = model.encode_sequence(frames).numpy()          # (n, T, D)
    pos = np.stack([s[:, :2] for s in states_list])    # (n, T, 2)
    predict, _w = ridge_fit(z.reshape(-1, z.shape[-1]),
                            pos.reshape(-1, 2))
    info = {"seed_base": seed_base,
            "n_frames_fit": int(z.shape[0] * z.shape[1])}
    return predict, info


def probe_r2(model: ActionJEPA, predict, seed_base: int,
             n_clips: int = 128) -> dict:
    """Position R^2 of a fitted probe on a held-out split."""
    from .xray import r2_score
    frames_np, states_list, _ = make_interactive_sequences(
        n_clips, seed=seed_base)
    z = model.encode_sequence(torch.from_numpy(frames_np)).numpy()
    pos = np.stack([s[:, :2] for s in states_list])
    pred = predict(z.reshape(-1, z.shape[-1]))
    r2 = r2_score(pos.reshape(-1, 2), pred)
    return {"x": float(r2[0]), "y": float(r2[1])}


@torch.no_grad()
def _roll_candidates(model: ActionJEPA, z0: torch.Tensor,
                     z1: torch.Tensor,
                     candidates: np.ndarray) -> torch.Tensor:
    """Roll the learned predictor over (N, H) candidate action
    sequences from the context [z0, z1]; return the predicted final
    embeddings (N, D) -- the imagined embedding of frame H+1."""
    n, h_max = candidates.shape
    d = z0.shape[-1]
    cur = torch.stack([z0, z1], dim=0).unsqueeze(0).repeat(n, 1, 1)
    cand = torch.from_numpy(candidates)
    for h in range(h_max):
        ctx = cur.reshape(n, model.context * d)
        nxt = model.predict_next(ctx, cand[:, h])
        cur = torch.cat([cur[:, 1:], nxt.unsqueeze(1)], dim=1)
    return cur[:, -1]


def plan_learned(model: ActionJEPA, probe_predict, frames2: np.ndarray,
                 goal_center: np.ndarray,
                 candidates: np.ndarray) -> np.ndarray:
    """Choose an action sequence using ONLY the learned model.

    frames2: (2, 1, 32, 32) -- the episode's first two frames. This
    function receives no state and calls no simulator code: it
    encodes the frames, imagines every candidate with the learned
    predictor, decodes the imagined final positions with the
    probe, and returns the candidate closest to the goal centre.
    """
    frames = torch.from_numpy(np.asarray(frames2, dtype=np.float32))
    z = model.encode_sequence(frames.unsqueeze(0))[0]      # (2, D)
    final_z = _roll_candidates(model, z[0], z[1], candidates)
    pos = probe_predict(final_z.numpy())                   # (N, 2)
    dist = np.linalg.norm(pos - np.asarray(goal_center), axis=1)
    return candidates[int(np.argmin(dist))]


def plan_oracle(state1: np.ndarray, goal_center: np.ndarray,
                candidates: np.ndarray) -> np.ndarray:
    """ORACLE baseline (labelled): the identical shooting procedure
    rolled through the TRUE simulator from the true state s_1.
    Vectorised over candidates; never used by plan_learned."""
    from .interactive import step_batch
    n, h_max = candidates.shape
    states = np.repeat(np.asarray(state1)[None, :], n, axis=0)
    for h in range(h_max):
        states = step_batch(states, candidates[:, h])
    dist = np.linalg.norm(states[:, :2] - np.asarray(goal_center),
                          axis=1)
    return candidates[int(np.argmin(dist))]


def final_distance(state: np.ndarray, goal_center: np.ndarray) -> float:
    return float(np.linalg.norm(state[:2] - np.asarray(goal_center)))


def inside_goal(state: np.ndarray, goal_center: np.ndarray) -> bool:
    """Success: the ball's centre is inside the target square."""
    d = np.abs(state[:2] - np.asarray(goal_center))
    return bool(d[0] <= GOAL_HALF and d[1] <= GOAL_HALF)


def execute_and_score(state1: np.ndarray, sequence: np.ndarray,
                      goal_center: np.ndarray):
    """Execute a chosen sequence in the REAL simulator from s_1 and
    score it. Harness-side only -- the planners never see this."""
    final = execute_actions(state1, sequence)
    return inside_goal(final, goal_center), final_distance(
        final, goal_center)


def run_mpc_episode(model: ActionJEPA, probe_predict, state0: np.ndarray,
                    state1: np.ndarray, goal_center: np.ndarray,
                    candidates_fn, horizon: int = HORIZON):
    """Closed-loop MPC execution of ONE episode (S18.1, harness-side).

    Unlike plan_learned, this function DOES touch the true
    simulator -- it is the control loop, not the planner. At each
    step t it renders the last two TRUE states (the world as
    actually observed, never as imagined), asks plan_learned for
    the best sequence over the REMAINING horizon, executes ONLY
    that sequence's first action in the real simulator, and
    repeats. After `horizon` executed actions the ball sits at
    s_{horizon+1} -- the same final state the open-loop exam
    scores.

    candidates_fn(step_index, remaining) must return an
    (N, remaining) integer array of candidate action sequences;
    the caller owns the rng stream (S18.1: a dedicated stream,
    consumed in episode-then-step order).

    Returns (final_state, executed) with executed the (horizon,)
    int64 array of actions actually applied, in order.
    """
    states = [np.array(state0, dtype=np.float64),
              np.array(state1, dtype=np.float64)]
    executed = []
    for t in range(horizon):
        remaining = horizon - t
        frames2 = render(np.stack(states[-2:]))
        candidates = candidates_fn(t, remaining)
        seq = plan_learned(model, probe_predict, frames2,
                           goal_center, candidates)
        a = int(seq[0])
        executed.append(a)
        states.append(step_with_action(states[-1], a))
    return states[-1], np.array(executed, dtype=np.int64)
