"""v11: scale once more (S20).

The claims under test:
  * the configuration IS the pre-registered one (S20.1):
    v10's exact model and recipe (embedding 128, gentle dose
    K=4 at weight 0.3, clip 1.0) with data x4 again -- 8,192
    training clips from the base-31000 train stream only --
    and the declared epoch adjustment (20 epochs = 2,560
    optimiser steps at batch 64);
  * the data pipeline extends the SAME train stream to
    8,192: the first 2,048 clips of an 8,192 draw are
    bit-identical to a 2,048 draw (v10's training set) and
    the first 512 to a 512 draw (v8/v9's), a different base
    gives different clips, and the train base is none of
    the validation/test/planning bases;
  * the gentle-dose loss with the pre-registered constants
    is finite and backpropagates through the 128-d model
    (v11 shares v10's width end to end, pinned in
    test_scale_v10.py);
  * a tiny end-to-end v11 training run writes a loadable
    checkpoint and a complete log.
"""

import numpy as np
import torch

from src.action_model import ActionJEPA, action_jepa_rollout_loss
from src.interactive import (N_ACTIONS, PLAN_BASE, TEST_BASE,
                             TRAIN_BASE, VAL_BASE,
                             make_interactive_sequences)
from src.train_v11 import (EMB_DIM, EPOCHS, GRAD_CLIP_NORM, N_TRAIN,
                           ROLLOUT_STEPS, ROLLOUT_WEIGHT, train_v11)


def test_v11_config_is_the_preregistered_one():
    assert EMB_DIM == 128            # v10's width, unchanged
    assert N_TRAIN == 8192           # data x4 again vs v10
    assert EPOCHS == 20              # declared adjustment (S20.1)
    # 20 epochs x (8192 / 64) = 2,560 optimiser steps
    assert EPOCHS * (N_TRAIN // 64) == 2560
    # the gentle dose, unchanged from v8-steady/v10 (S17.1)
    assert (ROLLOUT_STEPS, ROLLOUT_WEIGHT) == (4, 0.3)
    assert GRAD_CLIP_NORM == 1.0


def test_train_stream_is_disjoint_from_eval_bases():
    assert TRAIN_BASE == 31000
    assert TRAIN_BASE not in (VAL_BASE, TEST_BASE, PLAN_BASE)


def test_stream_extends_to_8192_with_prefixes_bit_identical():
    # One sequential rng stream per base: an 8,192-clip draw
    # EXTENDS the shorter draws from the same base -- its
    # first 2,048 clips ARE v10's training set and its first
    # 512 ARE v8/v9's -- rather than resampling them.
    f8192, _, a8192 = make_interactive_sequences(8192,
                                                 seed=TRAIN_BASE)
    f2048, _, a2048 = make_interactive_sequences(2048,
                                                 seed=TRAIN_BASE)
    assert np.array_equal(f8192[:2048], f2048)
    assert np.array_equal(a8192[:2048], a2048)
    f512, _, a512 = make_interactive_sequences(512, seed=TRAIN_BASE)
    assert np.array_equal(f8192[:512], f512)
    assert np.array_equal(a8192[:512], a512)
    # the extension is genuinely new data, not repeats
    assert not np.array_equal(f8192[2048], f8192[0])
    f_test, _, _ = make_interactive_sequences(4, seed=TEST_BASE)
    assert not np.array_equal(f8192[:4], f_test)


def test_gentle_dose_loss_finite_and_backpropagates():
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


def test_train_v11_tiny_run_writes_loadable_checkpoint(tmp_path):
    log = train_v11(epochs=2, n_train=32, out_dir=tmp_path)
    assert log["emb_dim"] == 128
    assert log["n_train"] == 32
    assert (log["rollout_steps"], log["rollout_weight"]) == (4, 0.3)
    assert len(log["history"]) == 2
    assert all(np.isfinite(e["loss"]) for e in log["history"])
    ckpt = torch.load(tmp_path / "model.pt", weights_only=False)
    assert ckpt["variant"] == "v11" and ckpt["emb_dim"] == 128
    model = ActionJEPA(emb_dim=128, use_action=True)
    model.load_state_dict(ckpt["state_dict"])
