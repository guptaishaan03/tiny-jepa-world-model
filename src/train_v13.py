"""Train v13 committee members 1 and 2 (S22).

Usage:  python -m src.train_v13 --member 1
        python -m src.train_v13 --member 2

v13's committee (pre-registered in S22.1) is three members
of the EXACT v10 configuration (S19.1): ActionJEPA
(emb_dim=128), one-step loss + the arm-C rollout dose K=4
at weight 0.3, variance hinge, gradient clipping at norm
1.0, Adam 2e-3, batch 64, 2,048 clips, 30 epochs / 960
optimiser steps. The constants are imported from
src.train_v10 so they cannot drift from v10's.

The ONE change from v12's member training (S21): the data
stream. Member k trains on MEMBER_DATA_BASES[k]
(src.ensemble_v13): member 1 on the base-35000 stream,
member 2 on the base-36000 stream -- NOT the base-31000
stream all of v12's members shared. The RNG seeds are
S21's (member k at seed k), so a v13 member differs from
its v12 namesake only in where its clips come from.

  * member 0 IS the v10 checkpoint (artifacts/v10/
    model.pt), reused unmodified -- it is never trained
    here, and this module refuses member 0.

The training loop mirrors src.train_v10.train_v10
statement for statement (same order of RNG consumption:
manual_seed, data draw, model init, per-epoch randperm).

Writes: artifacts/v13/member<k>/model.pt and train_log.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .action_model import ActionJEPA, action_jepa_rollout_loss
from .ensemble import MEMBER_SEEDS
from .ensemble_v13 import MEMBER_DATA_BASES
from .interactive import make_interactive_sequences
from .model import count_parameters
from .train_v10 import (EMB_DIM, EPOCHS, GRAD_CLIP_NORM, N_TRAIN,
                        ROLLOUT_STEPS, ROLLOUT_WEIGHT)

ROOT = Path(__file__).resolve().parent.parent


def train_member(member: int, epochs: int = EPOCHS,
                 n_train: int = N_TRAIN, batch_size: int = 64,
                 lr: float = 2e-3,
                 out_dir: Path | None = None) -> dict:
    """Train v13 committee member 1 or 2 (S22.1). Member 0 is
    the v10 checkpoint and is refused here. The member's
    data stream is MEMBER_DATA_BASES[member] -- fixed by
    the design, not a parameter."""
    if member not in (1, 2):
        raise ValueError(
            f"v13 trains members 1 and 2 only; member {member} "
            "requested (member 0 is the v10 checkpoint, reused "
            "unmodified -- S22.1)")
    seed = MEMBER_SEEDS[member]
    data_base = MEMBER_DATA_BASES[member]
    torch.manual_seed(seed)
    frames_np, _, actions_np = make_interactive_sequences(
        n_train, seed=data_base)
    frames = torch.from_numpy(frames_np)
    actions = torch.from_numpy(actions_np)
    model = ActionJEPA(emb_dim=EMB_DIM, use_action=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_params = count_parameters(model)

    n = frames.shape[0]
    steps_per_epoch = (n + batch_size - 1) // batch_size
    history = []
    start = time.time()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        tot_loss = tot_pred = tot_roll = 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * batch_size:(i + 1) * batch_size]
            batch_f, batch_a = frames[idx], actions[idx]
            loss, pred_loss, roll_loss, _ = action_jepa_rollout_loss(
                model, batch_f, batch_a,
                rollout_steps=ROLLOUT_STEPS,
                rollout_weight=ROLLOUT_WEIGHT)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           GRAD_CLIP_NORM)
            opt.step()
            tot_loss += float(loss) * len(idx)
            tot_pred += float(pred_loss) * len(idx)
            tot_roll += float(roll_loss) * len(idx)
        history.append({"epoch": epoch + 1, "loss": tot_loss / n,
                        "pred_loss": tot_pred / n,
                        "rollout_loss": tot_roll / n})
        print(f"[v13-member{member}] epoch {epoch + 1:2d}/{epochs}  "
              f"loss {tot_loss / n:.4f}  pred_loss {tot_pred / n:.4f}  "
              f"rollout_loss {tot_roll / n:.4f}", flush=True)
    wall = time.time() - start

    if out_dir is None:
        out_dir = ROOT / "artifacts" / "v13" / f"member{member}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "variant": "v13",
                "member": member, "use_action": True,
                "emb_dim": EMB_DIM, "seed": seed,
                "data_base": data_base, "epochs": epochs,
                "n_train": n_train, "rollout_steps": ROLLOUT_STEPS,
                "rollout_weight": ROLLOUT_WEIGHT,
                "grad_clip_norm": GRAD_CLIP_NORM},
               out_dir / "model.pt")
    log = {"variant": "v13", "member": member, "params": n_params,
           "emb_dim": EMB_DIM, "epochs": epochs, "n_train": n_train,
           "data_base": data_base, "seed": seed,
           "rollout_steps": ROLLOUT_STEPS,
           "rollout_weight": ROLLOUT_WEIGHT,
           "grad_clip_norm": GRAD_CLIP_NORM,
           "optimiser_steps": epochs * steps_per_epoch,
           "train_wall_seconds": wall,
           "first_pred_loss": history[0]["pred_loss"],
           "final_pred_loss": history[-1]["pred_loss"],
           "first_rollout_loss": history[0]["rollout_loss"],
           "final_rollout_loss": history[-1]["rollout_loss"],
           "history": history}
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"[v13-member{member}] params {n_params:,}  "
          f"data base {data_base}  seed {seed}  "
          f"train wall time {wall:.1f}s  "
          f"pred_loss {history[0]['pred_loss']:.4f} -> "
          f"{history[-1]['pred_loss']:.4f}  "
          f"rollout_loss {history[0]['rollout_loss']:.4f} -> "
          f"{history[-1]['rollout_loss']:.4f}")
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    train_member(member=args.member, epochs=args.epochs,
                 n_train=args.n_train, out_dir=args.out_dir)
