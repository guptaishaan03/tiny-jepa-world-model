"""v8: the interactive world -- the passive world of src/data.py plus a hand.

Same box, same ball, same gravity/restitution, same renderer. The ONE
change: at each step an action adds an impulse to the ball's velocity
BEFORE the ordinary physics step:

    a in {0: no-op, 1: push-left, 2: push-right, 3: push-up, 4: push-down}
    v <- v + impulse(a)          (impulse = 1.5 px/frame, S17.1)
    s' <- physics_step(s with the new v)

A push changes the velocity; the position then moves exactly as the
physics dictates, so the ball's motion stays continuous -- a push is
not a teleport (design probe, S17.1: with impulse 1.5 a single push
moves the +8-step position a median 7.8 px, while the largest
single-step position jump in any pushed run is 5.2 px; the teleport
trick of the passive world jumps >= 8 px in one step).

Conventions (S17.1): a_t is the action applied to state s_t to
produce s_{t+1}; a clip stores one action per state and the last
state's action is unused. Training/validation/test clips follow a
uniform random policy (each action with probability 1/5 at every
step), so all five actions are covered everywhere.

src/data.py is NOT modified: the passive possible/impossible
generators keep their exact historical behaviour.
"""

from __future__ import annotations

import numpy as np

from .data import N_FRAMES, _initial_state, _step, render

N_ACTIONS = 5
ACTION_NAMES = ("no-op", "push-left", "push-right", "push-up",
                "push-down")
IMPULSE = 1.5
# (dvx, dvy) per action. Screen y grows downward, so push-up is -y.
ACTION_IMPULSES = IMPULSE * np.array(
    [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])

# Split bases (S17.1): fresh, disjoint from every prior split
# (prior bases: 1000-3000, 11000-13000, 22000-23000).
TRAIN_BASE = 31000
VAL_BASE = 32000
TEST_BASE = 33000
PLAN_BASE = 34000


def apply_action(state: np.ndarray, action: int) -> np.ndarray:
    """State with the action's impulse added to its velocity."""
    out = np.array(state, dtype=np.float64, copy=True)
    out[2] += ACTION_IMPULSES[action][0]
    out[3] += ACTION_IMPULSES[action][1]
    return out


def step_with_action(state: np.ndarray, action: int) -> np.ndarray:
    """One interactive step: impulse first, then the ordinary physics."""
    return _step(apply_action(state, action), bounce=True)


def step_batch(states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Vectorised step_with_action over (M, 4) states / (M,) actions.

    Implements exactly the same physics as src.data._step (gravity,
    move, wall bounce with restitution and clamping), batched. Used
    by the oracle planner, which rolls thousands of candidate
    sequences through the true simulator; a test pins it to
    step_with_action element-for-element.
    """
    from .data import FRAME, GRAVITY, RADIUS, RESTITUTION
    s = np.array(states, dtype=np.float64, copy=True)
    s[:, 2] += ACTION_IMPULSES[actions, 0]
    s[:, 3] += ACTION_IMPULSES[actions, 1]
    s[:, 3] += GRAVITY
    s[:, 0] += s[:, 2]
    s[:, 1] += s[:, 3]
    lo, hi = RADIUS, FRAME - RADIUS
    hit = s[:, 0] < lo
    s[hit, 0] = lo
    s[hit, 2] = -s[hit, 2] * RESTITUTION
    hit = s[:, 0] > hi
    s[hit, 0] = hi
    s[hit, 2] = -s[hit, 2] * RESTITUTION
    hit = s[:, 1] < lo
    s[hit, 1] = lo
    s[hit, 3] = -s[hit, 3] * RESTITUTION
    hit = s[:, 1] > hi
    s[hit, 1] = hi
    s[hit, 3] = -s[hit, 3] * RESTITUTION
    return s


def simulate_interactive(rng: np.random.Generator,
                         n_frames: int = N_FRAMES,
                         actions: np.ndarray | None = None,
                         state0: np.ndarray | None = None):
    """One interactive trajectory. Returns (states, actions).

    states: (n_frames, 4); actions: (n_frames,) int -- actions[t]
    is applied to states[t] to produce states[t+1] (the last
    action is stored but unused). Missing actions are drawn from
    the uniform random policy; a missing initial state is drawn
    from the passive world's initial-state distribution.
    """
    if state0 is None:
        state0 = _initial_state(rng)
    if actions is None:
        actions = rng.integers(0, N_ACTIONS, size=n_frames)
    actions = np.asarray(actions, dtype=np.int64)
    states = np.empty((n_frames, 4), dtype=np.float64)
    states[0] = state0
    for t in range(n_frames - 1):
        states[t + 1] = step_with_action(states[t], int(actions[t]))
    return states, actions


def execute_actions(state: np.ndarray, actions) -> np.ndarray:
    """Apply an action sequence starting AT `state`; return the final
    state. actions[0] is applied to `state` itself."""
    s = np.array(state, dtype=np.float64, copy=True)
    for a in actions:
        s = step_with_action(s, int(a))
    return s


def make_interactive_sequences(n: int, seed: int,
                               n_frames: int = N_FRAMES):
    """Generate n random-policy interactive clips.

    Returns (frames, states_list, actions): frames (n, T, 1, 32, 32)
    float32 rendered exactly as the passive world renders; actions
    (n, T) int64. The rng stream discipline matches
    src.data.make_sequences (one generator, sequential draws).
    """
    from .data import FRAME
    rng = np.random.default_rng(seed)
    all_frames = np.empty((n, n_frames, 1, FRAME, FRAME), dtype=np.float32)
    all_actions = np.empty((n, n_frames), dtype=np.int64)
    states_list = []
    for i in range(n):
        states, actions = simulate_interactive(rng, n_frames=n_frames)
        all_frames[i] = render(states)
        all_actions[i] = actions
        states_list.append(states)
    return all_frames, states_list, all_actions
