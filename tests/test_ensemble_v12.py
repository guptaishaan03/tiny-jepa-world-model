"""v12: the committee planner (S21).

The claims under test:
  * the configuration IS the pre-registered one (S21.1):
    committee of 3, member seeds (0, 1, 2), penalty
    lambda = 1.0, and members 1-2 trained with v10's exact
    constants (imported from src.train_v10, so they cannot
    drift); member 0 is never trained (train_v12 refuses it
    -- it IS the v10 checkpoint);
  * combination happens in POSITION space only: members
    with DIFFERENT embedding widths can sit on the same
    committee, because their embeddings never meet -- each
    member is decoded by its own probe before anything is
    combined;
  * the penalty term is exactly lambda x disagreement,
    with disagreement = sqrt(var_x + var_y) across members
    (population variance): the score at lambda minus the
    score at lambda = 0 is lambda times that quantity, and
    disagreement is 0 when all members predict the same
    landing spot;
  * member probes are fitted on the train split only
    (fit base = the interactive TRAIN base, S17 protocol);
  * member 0 loads through the v10 checkpoint path and
    loading it does not modify the file (hash before ==
    hash after, weights equal);
  * a tiny end-to-end member training run writes a
    loadable checkpoint recording its seed.
"""

import hashlib

import numpy as np
import pytest
import torch

from src.action_model import ActionJEPA
from src.ensemble import (COMMITTEE_SIZE, MEMBER_SEEDS,
                          PENALTY_LAMBDA, committee_positions,
                          disagreement, ensemble_scores,
                          fit_member_probes, load_member,
                          member_checkpoint_path, plan_ensemble)
from src.interactive import TRAIN_BASE
from src.train_v10 import (EMB_DIM as V10_EMB_DIM,
                           EPOCHS as V10_EPOCHS,
                           GRAD_CLIP_NORM as V10_CLIP,
                           N_TRAIN as V10_N_TRAIN,
                           ROLLOUT_STEPS as V10_K,
                           ROLLOUT_WEIGHT as V10_W)
from src.train_v12 import (EMB_DIM, EPOCHS, GRAD_CLIP_NORM, N_TRAIN,
                           ROLLOUT_STEPS, ROLLOUT_WEIGHT, train_member)


def test_v12_constants_are_the_preregistered_ones():
    assert PENALTY_LAMBDA == 1.0          # S21.1, fixed in advance
    assert COMMITTEE_SIZE == 3
    assert MEMBER_SEEDS == (0, 1, 2)
    # members 1-2 use v10's exact configuration (S19.1)
    assert EMB_DIM == V10_EMB_DIM == 128
    assert N_TRAIN == V10_N_TRAIN == 2048
    assert EPOCHS == V10_EPOCHS == 30
    assert (ROLLOUT_STEPS, ROLLOUT_WEIGHT) == (V10_K, V10_W) == (4, 0.3)
    assert GRAD_CLIP_NORM == V10_CLIP == 1.0
    # 30 epochs x (2048 / 64) = 960 optimiser steps, as v10
    assert EPOCHS * (N_TRAIN // 64) == 960


def test_train_v12_refuses_member0():
    # Member 0 IS the v10 checkpoint (S21.1): reused, never
    # retrained.
    with pytest.raises(ValueError):
        train_member(0, epochs=1, n_train=8)


def test_disagreement_is_rms_spread_around_centroid():
    # All members predict the same landing spot -> 0.
    same = np.zeros((3, 5, 2))
    assert np.allclose(disagreement(same), 0.0)
    # Members at (0,0), (2,0), (4,0): centroid (2,0),
    # var_x = (4 + 0 + 4) / 3 = 8/3, var_y = 0.
    pos = np.array([[[0.0, 0.0]], [[2.0, 0.0]], [[4.0, 0.0]]])
    assert np.allclose(disagreement(pos), [np.sqrt(8.0 / 3.0)])
    # RMS distance to the centroid is the same number.
    centroid = pos.mean(axis=0)
    rms = np.sqrt(((pos - centroid) ** 2).sum(axis=-1).mean(axis=0))
    assert np.allclose(disagreement(pos), rms)


def test_penalty_term_is_exactly_lambda_times_disagreement():
    rng = np.random.default_rng(0)
    positions = rng.normal(size=(3, 64, 2)) * 3.0 + 16.0
    goal = np.array([16.0, 16.0])
    s0 = ensemble_scores(positions, goal, lam=0.0)
    s1 = ensemble_scores(positions, goal, lam=PENALTY_LAMBDA)
    s2 = ensemble_scores(positions, goal, lam=2.0)
    d = disagreement(positions)
    # lambda = 0 is the pure committee-mean control (S21.1)
    dists = np.linalg.norm(positions - goal, axis=-1)
    assert np.allclose(s0, dists.mean(axis=0))
    assert np.allclose(s1 - s0, PENALTY_LAMBDA * d)
    assert np.allclose(s2 - s0, 2.0 * d)
    # the default lam IS the pre-registered constant
    assert np.allclose(ensemble_scores(positions, goal), s1)


def _toy_probe(offset):
    """A probe stand-in: decode an embedding as its first two
    coordinates plus a fixed offset. Deliberately width-agnostic
    in the coordinates it reads, so members of different widths
    can share a committee -- which is only possible because
    combination happens after decoding."""
    def predict(z):
        out = np.zeros((z.shape[0], 2))
        out[:, 0] = z[:, 0] + offset
        out[:, 1] = z[:, 1]
        return out
    return predict


def test_combination_is_position_space_only(tmp_path):
    # Members with DIFFERENT embedding widths (8, 16, 32): if
    # anything combined their embeddings, the shapes would
    # collide. The committee must still plan, because each
    # member is decoded to a position first.
    torch.manual_seed(0)
    models = [ActionJEPA(emb_dim=d, use_action=True)
              for d in (8, 16, 32)]
    for m in models:
        m.eval()
    probes = [_toy_probe(0.0), _toy_probe(1.0), _toy_probe(2.0)]
    frames2 = np.random.default_rng(1).random((2, 1, 32, 32),
                                              dtype=np.float32)
    candidates = np.random.default_rng(2).integers(0, 5,
                                                   size=(16, 10))
    positions = committee_positions(models, probes, frames2,
                                    candidates)
    assert positions.shape == (3, 16, 2)
    seq = plan_ensemble(models, probes, frames2,
                        np.array([16.0, 16.0]), candidates)
    assert seq.shape == (10,)
    assert any(np.array_equal(seq, c) for c in candidates)


def test_member_probes_fit_on_train_split_only():
    torch.manual_seed(0)
    models = [ActionJEPA(emb_dim=8, use_action=True)
              for _ in range(COMMITTEE_SIZE)]
    probes, infos = fit_member_probes(models)
    assert len(probes) == COMMITTEE_SIZE
    for info in infos:
        # src.planner.fit_position_probe's declared base is
        # the interactive TRAIN base and nothing else (S17)
        assert info["seed_base"] == TRAIN_BASE == 31000
        assert info["n_frames_fit"] == 512 * 16


def test_member0_loads_v10_checkpoint_unmodified(tmp_path,
                                                monkeypatch):
    import src.evaluate_v10 as evaluate_v10
    # A stand-in v10 checkpoint at the member-0 location under
    # a redirected root (load_member(0) loads through
    # src.evaluate_v10.load_v10): loading member 0 must read
    # exactly that file and leave it byte-identical.
    torch.manual_seed(0)
    model = ActionJEPA(emb_dim=16, use_action=True)
    v10_dir = tmp_path / "artifacts" / "v10"
    v10_dir.mkdir(parents=True)
    ckpt_path = v10_dir / "model.pt"
    torch.save({"state_dict": model.state_dict(),
                "emb_dim": 16, "use_action": True}, ckpt_path)
    before = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    monkeypatch.setattr(evaluate_v10, "ROOT", tmp_path)
    loaded = load_member(0)
    after = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    assert before == after
    for k, v in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)


def test_member0_path_is_the_v10_checkpoint():
    p = member_checkpoint_path(0)
    assert p.name == "model.pt" and p.parent.name == "v10"
    p1 = member_checkpoint_path(1)
    assert p1.parent.name == "member1" and "v12" in p1.parts


def test_train_member_tiny_run_writes_loadable_checkpoint(tmp_path):
    log = train_member(2, epochs=2, n_train=32, out_dir=tmp_path)
    assert log["member"] == 2 and log["seed"] == MEMBER_SEEDS[2]
    assert log["emb_dim"] == 128 and log["n_train"] == 32
    assert (log["rollout_steps"], log["rollout_weight"]) == (4, 0.3)
    assert len(log["history"]) == 2
    assert all(np.isfinite(e["loss"]) for e in log["history"])
    ckpt = torch.load(tmp_path / "model.pt", weights_only=False)
    assert ckpt["variant"] == "v12" and ckpt["member"] == 2
    assert ckpt["seed"] == 2 and ckpt["emb_dim"] == 128
    model = ActionJEPA(emb_dim=128, use_action=True)
    model.load_state_dict(ckpt["state_dict"])
