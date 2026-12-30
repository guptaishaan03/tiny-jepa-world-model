"""v13 (S22): the data-diverse committee.

Pre-registered in S22.1. The committee is S21's, with ONE
change: where members 1 and 2's training data comes from.

  * member 0 IS the v10 checkpoint (artifacts/v10/model.pt),
    trained on the base-31000 stream at seed 0, reused
    unmodified -- exactly as in S21;
  * member 1: seed 1, trained on the base-35000 stream;
  * member 2: seed 2, trained on the base-36000 stream.

Each member is the exact v10 configuration (S19.1), each
trained on its OWN stream of 2,048 random-policy clips; the
three streams are pairwise disjoint and none touches the
evaluation bases (32000/33000/34000). S21's members were
triplets -- bit-identical data, seed-only differences -- and
their disagreement measured seed noise (diagnostic flat:
2.012 px in successes vs 2.003 px in failures). v13 asks
whether DATA diversity gives the members different blind
spots, so their disagreement can finally point at the
futures that fail.

Everything else is S21's, untouched: combination in
POSITION space only (each member decoded by its own ridge
probe -- fitted here on the first 512 clips of the
member's OWN training stream, the S17 protocol applied per
member; member 0's probe is therefore exactly S21's), the
score mean distance + PENALTY_LAMBDA x disagreement, with
PENALTY_LAMBDA imported from src.ensemble -- the same
constant object S21 pre-registered, carried over, never
re-tuned. The planner machinery itself (committee_positions,
disagreement, ensemble_scores, plan_ensemble) is
src.ensemble's, shared with v12.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .action_model import ActionJEPA
from .ensemble import (COMMITTEE_SIZE, MEMBER_SEEDS,
                       PENALTY_LAMBDA, checkpoint_sha256)
from .evaluate_v10 import load_v10
from .interactive import PLAN_BASE, TEST_BASE, VAL_BASE
from .planner import fit_position_probe

ROOT = Path(__file__).resolve().parent.parent

# S22.1: member k trains on the stream at MEMBER_DATA_BASES[k]
# (member 0's stream is the base-31000 stream v10 trained on).
MEMBER_DATA_BASES = (31000, 35000, 36000)
EVAL_BASES = (VAL_BASE, TEST_BASE, PLAN_BASE)
MEMBER0_CHECKPOINT = ROOT / "artifacts" / "v10" / "model.pt"

__all__ = [
    "COMMITTEE_SIZE", "MEMBER_SEEDS", "PENALTY_LAMBDA",
    "MEMBER_DATA_BASES", "EVAL_BASES", "MEMBER0_CHECKPOINT",
    "checkpoint_sha256", "member_checkpoint_path", "load_member",
    "load_committee", "fit_member_probes",
]


def member_checkpoint_path(member: int) -> Path:
    """Where member k's checkpoint lives. Member 0's path is
    the v10 checkpoint itself (S22.1: reused, never copied,
    never retrained); members 1 and 2 live under
    artifacts/v13/."""
    if member == 0:
        return MEMBER0_CHECKPOINT
    return ROOT / "artifacts" / "v13" / f"member{member}" / "model.pt"


def load_member(member: int) -> ActionJEPA:
    """Load v13 committee member k. Member 0 loads through
    src.evaluate_v10.load_v10 -- the v10 checkpoint file is
    only read, never written."""
    if member == 0:
        return load_v10()
    ckpt = torch.load(member_checkpoint_path(member),
                      weights_only=False)
    model = ActionJEPA(emb_dim=ckpt["emb_dim"],
                       use_action=ckpt["use_action"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def load_committee() -> list[ActionJEPA]:
    return [load_member(k) for k in range(COMMITTEE_SIZE)]


def fit_member_probes(models: list[ActionJEPA]):
    """One ridge probe per member, each fitted on that
    member's OWN training-stream embeddings only -- the
    first 512 clips of MEMBER_DATA_BASES[k], the S17
    protocol applied per member (S22.1). Member 0's probe
    is fitted on base 31000, exactly S21's probe. Returns
    (probes, infos); infos record the fit base per member."""
    probes, infos = [], []
    for model, base in zip(models, MEMBER_DATA_BASES):
        predict, info = fit_position_probe(model, seed_base=base)
        probes.append(predict)
        infos.append(info)
    return probes, infos
