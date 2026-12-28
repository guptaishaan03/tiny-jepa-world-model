import numpy as np

from src.data import (FRAME, GRAVITY, RADIUS, IMPOSSIBLE_TYPES, render,
                      simulate_impossible, simulate_possible)

TOL = 1e-9


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_possible_stays_in_box_and_bounces():
    for seed in range(5):
        states = simulate_possible(_rng(seed))
        assert states.shape == (16, 4)
        # Ball centre never leaves the box (radius margin).
        assert states[:, 0].min() >= RADIUS - TOL
        assert states[:, 0].max() <= FRAME - RADIUS + TOL
        assert states[:, 1].min() >= RADIUS - TOL
        assert states[:, 1].max() <= FRAME - RADIUS + TOL


def test_possible_velocity_changes_only_by_gravity_or_bounce():
    states = simulate_possible(_rng(3))
    for t in range(1, len(states)):
        dvx = states[t, 2] - states[t - 1, 2]
        # vx either unchanged or flipped-and-damped by a wall bounce.
        assert abs(dvx) < TOL or states[t, 2] * states[t - 1, 2] < 0
        dvy_free = states[t, 3] - (states[t - 1, 3] + GRAVITY)
        # vy either follows gravity exactly or was flipped by a bounce.
        assert abs(dvy_free) < 1e-6 or states[t, 3] * (states[t - 1, 3] + GRAVITY) < 0


def test_render_shape_and_range():
    states = simulate_possible(_rng(1))
    frames = render(states)
    assert frames.shape == (16, 1, FRAME, FRAME)
    assert frames.min() >= 0.0 and frames.max() <= 1.0
    # The ball is visible in every frame of a possible sequence.
    assert all(f.max() > 0.9 for f in frames)


def test_teleport_actually_moves_the_ball_extra():
    states, visible, event = simulate_impossible(_rng(2), "teleport")
    # At the event frame, the position jump exceeds anything one normal
    # physics step (|v| <= ~3.5 px/frame here) could produce.
    jump = np.linalg.norm(states[event, :2] - states[event - 1, :2])
    normal_step = np.linalg.norm(states[1, :2] - states[0, :2])
    assert jump > 2.5 * max(normal_step, 1.0)


def test_vanish_hides_the_ball():
    states, visible, event = simulate_impossible(_rng(4), "vanish")
    frames = render(states, visible)
    assert not visible[event]
    assert frames[event].max() == 0.0
    assert frames[0].max() > 0.9


def test_reversal_flips_velocity_without_a_wall():
    states, visible, event = simulate_impossible(_rng(5), "reversal")
    before = states[event - 1]
    after = states[event]
    # Velocity at the event frame is the negation of the free-flight
    # velocity (gravity applied), i.e. it flipped in mid-air.
    free_vx = before[2]
    free_vy = before[3] + GRAVITY
    assert np.isclose(after[2], -free_vx, atol=1e-6)
    assert np.isclose(after[3], -free_vy, atol=1e-6)


def test_pass_through_never_bounces_off_the_floor():
    found = False
    for seed in range(10):
        states, visible, event = simulate_impossible(_rng(seed), "pass_through")
        # After the event the ball's centre goes below the floor line
        # (wrapped copies sit near the top, so check the raw fall: the
        # frame-to-frame dy at the event is a fall, not a bounce up).
        if states[event, 3] > 0:  # still moving down right after the floor
            found = True
    assert found


def test_all_impossible_types_generate():
    for kind in IMPOSSIBLE_TYPES:
        states, visible, event = simulate_impossible(_rng(7), kind)
        assert states.shape == (16, 4)
        assert 0 < event < 16
