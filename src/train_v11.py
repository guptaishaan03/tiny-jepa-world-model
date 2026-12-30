"""Train v11 (S20): scale once more -- data x16 on the winning recipe.

Usage:  python -m src.train_v11 [--out-dir artifacts/v11]

v11 is v10's EXACT configuration -- ActionJEPA(emb_dim=128),
the v8-steady recipe (one-step loss + the arm-C rollout dose
K=4 at weight 0.3, variance hinge, gradient clipping at norm
1.0, Adam 2e-3, batch 64, seed 0) -- with the ONE intervention
pre-registered in S20.1:

  data x4 again: 8,192 random-policy clips drawn from the
  SAME base-31000 train stream as S17-S19
  (make_interactive_sequences(8192, seed=31000); clips
  0-2047 of the draw are bit-identical to v10's training
  set and clips 0-511 to v8/v9's, both verified before
  training -- the draw extends the stream, it does not
  resample it; no validation/test/planning base leaks).

Declared epoch adjustment (S20.1, made before training from
a timing probe that measured 0.53 s/step on this machine):
20 epochs over 8,192 clips = 2,560 optimiser steps
(projected ~23 min, inside the ~25 min cap; v10's 30 epochs
at this data size would project ~34 min). Steps grow x2.67
while data grows x4.

Writes: <out-dir>/model.pt, <out-dir>/train_log.json
(default out-dir: artifacts/v11).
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

EMB_DIM = 128            # v10's width, unchanged (S20.1)
N_TRAIN = 8192           # the intervention: data x4 again (S20.1)
EPOCHS = 20              # declared adjustment: 2,560 steps (S20.1)
ROLLOUT_STEPS = 4        # arm-C dose, exactly as v8-steady/v10
ROLLOUT_WEIGHT = 0.3     # arm-C dose, exactly as v8-steady/v10
GRAD_CLIP_NORM = 1.0     # as on the v8-steady/v10 path


def train_v11(epochs: int = EPOCHS, n_train: int = N_TRAIN,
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
        print(f"[v11] epoch {epoch + 1:2d}/{epochs}  "
              f"loss {tot_loss / n:.4f}  pred_loss {tot_pred / n:.4f}  "
              f"rollout_loss {tot_roll / n:.4f}", flush=True)
    wall = time.time() - start

    if out_dir is None:
        out_dir = ROOT / "artifacts" / "v11"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "variant": "v11",
                "use_action": True, "emb_dim": EMB_DIM, "seed": seed,
                "data_base": data_base, "epochs": epochs,
                "n_train": n_train, "rollout_steps": ROLLOUT_STEPS,
                "rollout_weight": ROLLOUT_WEIGHT,
                "grad_clip_norm": GRAD_CLIP_NORM},
               out_dir / "model.pt")
    log = {"variant": "v11", "params": n_params, "emb_dim": EMB_DIM,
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
    print(f"[v11] params {n_params:,}  train wall time {wall:.1f}s  "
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
    train_v11(epochs=args.epochs, n_train=args.n_train, seed=args.seed,
              data_base=args.data_base, out_dir=args.out_dir)
