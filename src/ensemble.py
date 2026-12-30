"""v12 (S21): the committee planner that distrusts shaky futures.

Pre-registered in S21.1. Three independently trained members of
the exact v10 configuration (S19.1) judge every candidate
future:

  * member 0 IS the v10 checkpoint (artifacts/v10/model.pt),
    loaded unmodified;
  * members 1 and 2 are the same recipe at RNG seeds 1 and 2
    (src.train_v12), trained on bit-identical data.

Independently trained embeddings live in different coordinate
systems, so NOTHING is ever combined in embedding space. Each
member encodes the two frames and rolls its OWN predictor in
its OWN embedding space (the identical rollout src.planner
uses for the solo planner), decodes its OWN predicted final
ball position with its OWN ridge probe (fitted on train-split
embeddings only, the S17 protocol), and only the decoded
positions -- two numbers per member per candidate -- meet.

Committee score for candidate c (S21.1, constants fixed
before any ensemble number existed):

    score(c) = mean_m d_m(c)  +  PENALTY_LAMBDA * disagreement(c)

with d_m(c) member m's decoded distance to the goal centre
and disagreement(c) = sqrt(var_x + var_y) of the members'
predicted positions (population variance across members) --
the RMS distance of the members' predicted landing spots
from their own centroid, in pixels. PENALTY_LAMBDA = 1.0.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from .action_model import ActionJEPA
from .evaluate_v10 import load_v10
from .planner import _roll_candidates, fit_position_probe

ROOT = Path(__file__).resolve().parent.parent

PENALTY_LAMBDA = 1.0            # S21.1: fixed before training
COMMITTEE_SIZE = 3              # S21.1
MEMBER_SEEDS = (0, 1, 2)        # S21.1: member k trains at seed k
MEMBER0_CHECKPOINT = (ROOT / "artifacts" / "v10" / "model.pt")


def member_checkpoint_path(member: int) -> Path:
    """Where member k's checkpoint lives. Member 0's path is
    the v10 checkpoint itself (S21.1: reused, never copied,
    never retrained)."""
    if member == 0:
        return MEMBER0_CHECKPOINT
    return ROOT / "artifacts" / "v12" / f"member{member}" / "model.pt"


def load_member(member: int) -> ActionJEPA:
    """Load committee member k. Member 0 loads through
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


def checkpoint_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_member_probes(models: list[ActionJEPA]):
    """One ridge probe per member, each fitted on that member's
    TRAIN-split embeddings only (src.planner.fit_position_probe's
    default base is the interactive train base -- the S17
    protocol). Returns (probes, infos); infos record the fit
    base per member."""
    probes, infos = [], []
    for model in models:
        predict, info = fit_position_probe(model)
        probes.append(predict)
        infos.append(info)
    return probes, infos


def member_final_positions(model: ActionJEPA, probe_predict,
                           frames2: np.ndarray,
                           candidates: np.ndarray) -> np.ndarray:
    """Member m's decoded predicted final position for every
    candidate: (N, 2). The rollout is src.planner's own
    (_roll_candidates), so a member planning solo from these
    positions makes exactly src.planner.plan_learned's choice.
    Everything up to the probe stays inside the member's own
    embedding space."""
    frames = torch.from_numpy(np.asarray(frames2, dtype=np.float32))
    z = model.encode_sequence(frames.unsqueeze(0))[0]      # (2, D)
    final_z = _roll_candidates(model, z[0], z[1], candidates)
    return probe_predict(final_z.numpy())                  # (N, 2)


def committee_positions(models: list[ActionJEPA], probes: list,
                        frames2: np.ndarray,
                        candidates: np.ndarray) -> np.ndarray:
    """(M, N, 2): every member's decoded final position for
    every candidate. This stack of POSITIONS is the first
    place members' outputs ever meet (S21.1)."""
    return np.stack([
        member_final_positions(model, probe, frames2, candidates)
        for model, probe in zip(models, probes)])


def disagreement(positions: np.ndarray) -> np.ndarray:
    """(M, N, 2) -> (N,): sqrt(var_x + var_y) across members
    (population variance) -- the RMS distance of the members'
    predicted landing spots from their own centroid, in px."""
    var = positions.var(axis=0)                            # (N, 2)
    return np.sqrt(var.sum(axis=-1))


def ensemble_scores(positions: np.ndarray, goal_center: np.ndarray,
                    lam: float = PENALTY_LAMBDA) -> np.ndarray:
    """(M, N, 2) -> (N,): mean member distance to the goal
    centre + lam * disagreement. lam = PENALTY_LAMBDA (1.0)
    is the pre-registered planner; lam = 0 is the S21.1
    committee-mean control."""
    dists = np.linalg.norm(
        positions - np.asarray(goal_center, dtype=np.float64),
        axis=-1)                                           # (M, N)
    return dists.mean(axis=0) + lam * disagreement(positions)


def plan_ensemble(models: list[ActionJEPA], probes: list,
                  frames2: np.ndarray, goal_center: np.ndarray,
                  candidates: np.ndarray,
                  lam: float = PENALTY_LAMBDA) -> np.ndarray:
    """Choose an action sequence with the committee: roll every
    member, combine in position space, return the candidate
    with the lowest committee score. Like plan_learned, this
    receives no state and calls no simulator code."""
    positions = committee_positions(models, probes, frames2,
                                    candidates)
    scores = ensemble_scores(positions, goal_center, lam)
    return candidates[int(np.argmin(scores))]


def plan_ensemble_details(models: list[ActionJEPA], probes: list,
                          frames2: np.ndarray,
                          goal_center: np.ndarray,
                          candidates: np.ndarray,
                          lam: float = PENALTY_LAMBDA) -> dict:
    """plan_ensemble plus the audit trail the S21 evaluation
    records: the (M, N, 2) positions, the chosen index, and
    the chosen candidate's mean distance / disagreement /
    score under this lam."""
    positions = committee_positions(models, probes, frames2,
                                    candidates)
    scores = ensemble_scores(positions, goal_center, lam)
    disag = disagreement(positions)
    dists = np.linalg.norm(
        positions - np.asarray(goal_center, dtype=np.float64),
        axis=-1)
    j = int(np.argmin(scores))
    return {"sequence": candidates[j], "chosen_index": j,
            "positions": positions, "scores": scores,
            "chosen_disagreement": float(disag[j]),
            "chosen_mean_distance": float(dists[:, j].mean()),
            "chosen_score": float(scores[j])}
