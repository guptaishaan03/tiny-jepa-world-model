"""v13: the data-diverse committee (S22).

The claims under test:
  * the configuration IS the pre-registered one (S22.1):
    committee of 3, member seeds (0, 1, 2) shared with
    S21, penalty lambda = 1.0 -- the SAME constant object
    src.ensemble pre-registered for v12, carried over,
    not re-tuned -- and members 1-2 trained with v10's
    exact constants (imported from src.train_v10);
  * the ONLY change from v12 is the data: member k trains
    on MEMBER_DATA_BASES[k] = (31000, 35000, 36000), the
    three streams are pairwise disjoint, and none of them
    touches an evaluation base (32000/33000/34000);
  * member 0 is never trained (train_v13 refuses it --
    it IS the v10 checkpoint), and members 1-2's
    checkpoints/logs record their own stream base and
    seed, identical in every other constant;
  * combination happens in POSITION space only (the
    shared src.ensemble machinery): members with
    DIFFERENT embedding widths can sit on the same
    committee, because each member is decoded by its own
    probe before anything is combined;
  * member probes are fitted on the member's OWN train
    stream only (fit base = MEMBER_DATA_BASES[k], the
    S17 protocol applied per member);
  * member 0 loads through the v10 checkpoint path and
    loading it does not modify the file.
"""

import hashlib

import numpy as np
import pytest
import torch

import src.ensemble as ensemble_v12
from src.action_model import ActionJEPA
from src.ensemble_v13 import (COMMITTEE_SIZE, MEMBER_DATA_BASES,
                              MEMBER_SEEDS, PENALTY_LAMBDA,
                              fit_member_probes, load_member,
                              member_checkpoint_path)
from src.ensemble import committee_positions, plan_ensemble
from src.interactive import (PLAN_BASE, TEST_BASE, VAL_BASE,
                             make_interactive_sequences)
from src.train_v10 import (EMB_DIM as V10_EMB_DIM,
                           EPOCHS as V10_EPOCHS,
                           GRAD_CLIP_NORM as V10_CLIP,
                           N_TRAIN as V10_N_TRAIN,
                           ROLLOUT_STEPS as V10_K,
                           ROLLOUT_WEIGHT as V10_W)
from src.train_v13 import (EMB_DIM, EPOCHS, GRAD_CLIP_NORM, N_TRAIN,
                           ROLLOUT_STEPS, ROLLOUT_WEIGHT, train_member)


def test_v13_constants_are_the_preregistered_ones():
    # lambda is S21.1's constant itself -- the same object,
    # carried over, not a re-typed 1.0 (S22.1)
    assert PENALTY_LAMBDA is ensemble_v12.PENALTY_LAMBDA == 1.0
    assert COMMITTEE_SIZE == 3
    assert MEMBER_SEEDS is ensemble_v12.MEMBER_SEEDS == (0, 1, 2)
    # the one change from v12: the streams (S22.1)
    assert MEMBER_DATA_BASES == (31000, 35000, 36000)
    # members 1-2 use v10's exact configuration (S19.1)
    assert EMB_DIM == V10_EMB_DIM == 128
    assert N_TRAIN == V10_N_TRAIN == 2048
    assert EPOCHS == V10_EPOCHS == 30
    assert (ROLLOUT_STEPS, ROLLOUT_WEIGHT) == (V10_K, V10_W) == (4, 0.3)
    assert GRAD_CLIP_NORM == V10_CLIP == 1.0
    # 30 epochs x (2048 / 64) = 960 optimiser steps, as v10
    assert EPOCHS * (N_TRAIN // 64) == 960


def test_member_streams_are_distinct_and_avoid_eval_bases():
    assert len(set(MEMBER_DATA_BASES)) == COMMITTEE_SIZE
    eval_bases = {VAL_BASE, TEST_BASE, PLAN_BASE}
    assert eval_bases == {32000, 33000, 34000}
    assert set(MEMBER_DATA_BASES).isdisjoint(eval_bases)


def _clip_hashes(base: int, n: int = 16) -> set:
    _, states_list, _ = make_interactive_sequences(n, seed=base)
    return {hashlib.sha256(s.tobytes()).hexdigest()
            for s in states_list}


def test_training_streams_are_pairwise_disjoint():
    # Every member's stream, and every evaluation stream,
    # hashed clip by clip: no clip appears in two streams
    # (S22.1's disjointness claim, verified on real draws).
    bases = list(MEMBER_DATA_BASES) + [VAL_BASE, TEST_BASE, PLAN_BASE]
    seen = {}
    for base in bases:
        hashes = _clip_hashes(base)
        assert len(hashes) == 16
        for other, other_hashes in seen.items():
            assert hashes.isdisjoint(other_hashes), (
                f"streams at bases {base} and {other} share a clip")
        seen[base] = hashes


def test_train_v13_refuses_member0():
    # Member 0 IS the v10 checkpoint (S22.1): reused, never
    # retrained.
    with pytest.raises(ValueError):
        train_member(0, epochs=1, n_train=8)


def test_member_probes_fit_on_own_stream_only():
    torch.manual_seed(0)
    models = [ActionJEPA(emb_dim=8, use_action=True)
              for _ in range(COMMITTEE_SIZE)]
    probes, infos = fit_member_probes(models)
    assert len(probes) == COMMITTEE_SIZE
    for k, info in enumerate(infos):
        # each member's probe is fitted on ITS OWN training
        # stream and nothing else (S22.1)
        assert info["seed_base"] == MEMBER_DATA_BASES[k]
        assert info["n_frames_fit"] == 512 * 16


def _toy_probe(offset):
    """A probe stand-in: decode an embedding as its first two
    coordinates plus a fixed offset (as in the v12 tests)."""
    def predict(z):
        out = np.zeros((z.shape[0], 2))
        out[:, 0] = z[:, 0] + offset
        out[:, 1] = z[:, 1]
        return out
    return predict


def test_combination_is_position_space_only(tmp_path):
    # Members with DIFFERENT embedding widths (8, 16, 32):
    # if anything combined their embeddings, the shapes
    # would collide. The committee must still plan, because
    # each member is decoded to a position first -- and the
    # planner's default penalty weight is v13's lambda,
    # which IS v12's pre-registered constant.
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


def test_member_paths():
    p = member_checkpoint_path(0)
    assert p.name == "model.pt" and p.parent.name == "v10"
    for k in (1, 2):
        pk = member_checkpoint_path(k)
        assert pk.parent.name == f"member{k}" and "v13" in pk.parts


def test_member0_loads_v10_checkpoint_unmodified(tmp_path,
                                                monkeypatch):
    import src.evaluate_v10 as evaluate_v10
    # A stand-in v10 checkpoint at the member-0 location
    # under a redirected root (load_member(0) loads through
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


def test_train_members_tiny_runs_record_their_streams(tmp_path):
    # Two tiny end-to-end member runs: identical in every
    # recorded constant EXCEPT the stream base and the seed
    # -- the whole v13 design in miniature.
    log1 = train_member(1, epochs=2, n_train=32,
                        out_dir=tmp_path / "m1")
    log2 = train_member(2, epochs=2, n_train=32,
                        out_dir=tmp_path / "m2")
    assert log1["data_base"] == 35000 and log1["seed"] == 1
    assert log2["data_base"] == 36000 and log2["seed"] == 2
    for key in ("emb_dim", "epochs", "n_train", "rollout_steps",
                "rollout_weight", "grad_clip_norm", "params"):
        assert log1[key] == log2[key]
    assert log1["emb_dim"] == 128
    assert (log1["rollout_steps"], log1["rollout_weight"]) == (4, 0.3)
    for sub, member, base, seed in (("m1", 1, 35000, 1),
                                    ("m2", 2, 36000, 2)):
        ckpt = torch.load(tmp_path / sub / "model.pt",
                          weights_only=False)
        assert ckpt["variant"] == "v13" and ckpt["member"] == member
        assert ckpt["data_base"] == base and ckpt["seed"] == seed
        assert ckpt["emb_dim"] == 128
        model = ActionJEPA(emb_dim=128, use_action=True)
        model.load_state_dict(ckpt["state_dict"])
