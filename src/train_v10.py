"""Train v10 (S19): scale the gentle dose.

Usage:  python -m src.train_v10 [--out-dir artifacts/v10]

v10 is v8-steady -- the identical recipe (ActionJEPA with the
action channel, one-step loss + the arm-C rollout dose K=4 at
weight 0.3, gradient clipping at norm 1.0, Adam 2e-3, batch 64,
seed 0) -- with the ONE intervention pre-registered in S19.1:
the scale package, declared as a single change:

  (a) data x4: 2,048 random-policy clips drawn from the SAME
      base-31000 train stream as S17/S18
      (make_interactive_sequences(2048, seed=31000); clips
      0-511 of the draw are bit-identical to v8/v9's training
      set, clips 512-2047 are fresh draws further down the
      same stream -- no validation/test/planning base leaks);
  (b) embedding 64 -> 128 (ActionJEPA(emb_dim=128): encoder
      head's final projection and the predictor's input/output
      widen; conv trunk and predictor hidden width unchanged;
      237,824 parameters vs steady's 204,800);
  (c) steps: 30 epochs over 2,048 clips = 960 optimiser steps
      (4x v8-steady's 240).

Writes: <out-dir>/model.pt, <out-dir>/train_log.json
(default out-dir: artifacts/v10).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .action_model import ActionJEPA, action_jepa_rollout_loss
from .interactive import TRAIN_BASE, make_interactive_sequences
from .model import count_parameters

ROOT = Path(__file__).resolve().parent.parent

EMB_DIM = 128            # scale package (b), S19.1
N_TRAIN = 2048           # scale package (a), S19.1
EPOCHS = 30              # scale package (c): 960 steps, S19.1
ROLLOUT_STEPS = 4        # arm-C dose, exactly as v8-steady (S17.1)
ROLLOUT_WEIGHT = 0.3     # arm-C dose, exactly as v8-steady (S17.1)
GRAD_CLIP_NORM = 1.0     # as on the v8-steady path (S17.1)


def train_v10(epochs: int = EPOCHS, n_train: int = N_TRAIN,
              seed: int = 0, batch_size: int = 64, lr: float = 2e-3,
              data_base: int = TRAIN_BASE,
              out_dir: Path | None = None) -> dict:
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
        print(f"[v10] epoch {epoch + 1:2d}/{epochs}  "
              f"loss {tot_loss / n:.4f}  pred_loss {tot_pred / n:.4f}  "
              f"rollout_loss {tot_roll / n:.4f}", flush=True)
    wall = time.time() - start

    if out_dir is None:
        out_dir = ROOT / "artifacts" / "v10"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "variant": "v10",
                "use_action": True, "emb_dim": EMB_DIM, "seed": seed,
                "data_base": data_base, "epochs": epochs,
                "n_train": n_train, "rollout_steps": ROLLOUT_STEPS,
                "rollout_weight": ROLLOUT_WEIGHT,
                "grad_clip_norm": GRAD_CLIP_NORM},
               out_dir / "model.pt")
    log = {"variant": "v10", "params": n_params, "emb_dim": EMB_DIM,
           "epochs": epochs, "n_train": n_train,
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
    print(f"[v10] params {n_params:,}  train wall time {wall:.1f}s  "
          f"pred_loss {history[0]['pred_loss']:.4f} -> "
          f"{history[-1]['pred_loss']:.4f}  "
          f"rollout_loss {history[0]['rollout_loss']:.4f} -> "
          f"{history[-1]['rollout_loss']:.4f}")
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-base", type=int, default=TRAIN_BASE)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    train_v10(epochs=args.epochs, n_train=args.n_train, seed=args.seed,
              data_base=args.data_base, out_dir=args.out_dir)
