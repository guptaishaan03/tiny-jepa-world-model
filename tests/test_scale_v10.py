"""v10: scale the gentle dose (S19).

The claims under test:
  * the scale package's constants ARE the pre-registered ones
    (S19.1): embedding 128, 2,048 training clips from the
    base-31000 train stream only, 30 epochs, and the gentle
    dose unchanged -- K=4 rollout at weight 0.3, clip 1.0;
  * the data pipeline draws only from the declared train
    stream: the first k clips of an n-clip draw from base
    31000 are bit-identical to a k-clip draw from the same
    base (one sequential rng stream, so v10's first 512
    clips ARE v8/v9's training set), a different base gives
    different clips, and the train base is none of the
    validation/test/planning bases;
  * the embedding width is 128 end to end: the encoder emits
    128-d notes, sequence encodings are 128-d, the predictor
    consumes [z, z, one-hot(a)] at width 2*128 + 5 and emits
    128-d predictions;
  * the gentle-dose loss with the pre-registered constants is
    finite and backpropagates through a 128-d model;
  * a 128-d model plans through the shared S17 harness path
    (plan_learned returns one of the candidate sequences);
  * a tiny end-to-end v10 training run writes a loadable
    128-d checkpoint and a complete log.
"""

import numpy as np
import torch

from src.action_model import ActionJEPA, action_jepa_rollout_loss
from src.data import _initial_state, _step
from src.interactive import (N_ACTIONS, PLAN_BASE, TEST_BASE,
                             TRAIN_BASE, VAL_BASE,
                             make_interactive_sequences)
from src.planner import fit_position_probe, plan_learned
from src.train_v10 import (EMB_DIM, EPOCHS, GRAD_CLIP_NORM, N_TRAIN,
                           ROLLOUT_STEPS, ROLLOUT_WEIGHT, train_v10)


def test_v10_config_is_the_preregistered_scale_package():
    assert EMB_DIM == 128
    assert N_TRAIN == 2048
    assert EPOCHS == 30
    # the gentle dose, unchanged from v8-steady (S17.1)
    assert (ROLLOUT_STEPS, ROLLOUT_WEIGHT) == (4, 0.3)
    assert GRAD_CLIP_NORM == 1.0


def test_train_stream_is_disjoint_from_eval_bases():
    assert TRAIN_BASE == 31000
    assert TRAIN_BASE not in (VAL_BASE, TEST_BASE, PLAN_BASE)


def test_data_pipeline_extends_the_same_train_stream():
    # One sequential rng stream per base: the first 4 clips of
    # an 8-clip draw are bit-identical to a 4-clip draw, so
    # v10's 2,048-clip draw EXTENDS v8/v9's 512-clip set rather
    # than resampling it -- and a different base is a different
    # stream entirely.
    f8, _, a8 = make_interactive_sequences(8, seed=TRAIN_BASE)
    f4, _, a4 = make_interactive_sequences(4, seed=TRAIN_BASE)
    assert np.array_equal(f8[:4], f4)
    assert np.array_equal(a8[:4], a4)
    f_test, _, _ = make_interactive_sequences(4, seed=TEST_BASE)
    assert not np.array_equal(f8[:4], f_test)


def test_embedding_width_is_128_end_to_end():
    torch.manual_seed(0)
    model = ActionJEPA(emb_dim=EMB_DIM, use_action=True)
    model.eval()
    frames = torch.rand(2, 16, 1, 32, 32)
    with torch.no_grad():
        z = model.encode_sequence(frames)
        assert z.shape == (2, 16, 128)
        assert model.encode(frames[:, 0]).shape == (2, 128)
        # predictor door: [z_{t-1}, z_t, one-hot(a_t)] at 2*128+5
        first_linear = model.predictor.net[0]
        assert first_linear.in_features == 2 * 128 + N_ACTIONS
        assert first_linear.out_features == 128
        ctx = torch.cat([z[:, 0], z[:, 1]], dim=-1)
        acts = torch.zeros(2, dtype=torch.long)
        assert model.predict_next(ctx, acts).shape == (2, 128)


def test_gentle_dose_loss_finite_and_backpropagates_at_128():
    torch.manual_seed(0)
    model = ActionJEPA(emb_dim=EMB_DIM, use_action=True)
    frames = torch.rand(4, 16, 1, 32, 32)
    actions = torch.randint(0, N_ACTIONS, (4, 16))
    total, pred_loss, roll_loss, _ = action_jepa_rollout_loss(
        model, frames, actions, rollout_steps=ROLLOUT_STEPS,
        rollout_weight=ROLLOUT_WEIGHT)
    assert torch.isfinite(total) and torch.isfinite(roll_loss)
    total.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_v10_model_plans_through_the_shared_harness():
    torch.manual_seed(0)
    model = ActionJEPA(emb_dim=EMB_DIM, use_action=True)
    model.eval()
    predict, _ = fit_position_probe(model, n_clips=16)
    rng = np.random.default_rng(3)
    state0 = _initial_state(rng)
    state1 = _step(state0, bounce=True)
    from src.data import render
    frames2 = render(np.stack([state0, state1]))
    candidates = rng.integers(0, N_ACTIONS, size=(16, 10))
    seq = plan_learned(model, predict, frames2,
                       np.array([16.0, 16.0]), candidates)
    assert seq.shape == (10,)
    assert any(np.array_equal(seq, c) for c in candidates)


def test_train_v10_tiny_run_writes_loadable_checkpoint(tmp_path):
    log = train_v10(epochs=2, n_train=32, out_dir=tmp_path)
    assert log["emb_dim"] == 128
    assert (log["rollout_steps"], log["rollout_weight"]) == (4, 0.3)
    assert len(log["history"]) == 2
    assert all(np.isfinite(e["loss"]) for e in log["history"])
    ckpt = torch.load(tmp_path / "model.pt", weights_only=False)
    assert ckpt["variant"] == "v10" and ckpt["emb_dim"] == 128
    model = ActionJEPA(emb_dim=128, use_action=True)
    model.load_state_dict(ckpt["state_dict"])
