"""Train v9 (S18): planning-grade training of the action-conditioned
JEPA.

Usage:  python -m src.train_v9 [--out-dir artifacts/v9]

v9 is v8's model -- the identical ActionJEPA(use_action=True), the
identical interactive data (512 random-policy clips, base 31000) and
the identical recipe skeleton (30 epochs, Adam 2e-3, batch 64,
seed 0). The ONE change is the training loss, pre-registered in
S18.1: where v8 optimised one-step prediction only, v9 is graded
the way the planner tests it --

    total = 1.0 x one-step loss + 1.0 x rollout loss (K = 10)
            + variance hinge,

the rollout unrolled on the model's OWN predicted embeddings,
conditioned on each clip's true action sequence, per-step MSE
uniformly weighted. K = 10 is the planner's horizon H. Gradient
clipping at norm 1.0 is applied on every step (the v4 lesson and
the S17-steady precedent, declared up front in S18.1).

Writes: <out-dir>/model.pt, <out-dir>/train_log.json
(default out-dir: artifacts/v9).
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

ROLLOUT_STEPS = 10       # K: the planner's horizon H (S18.1)
ROLLOUT_WEIGHT = 1.0     # the main course, not the arm-C dose
GRAD_CLIP_NORM = 1.0     # declared up front (v4 lesson, S18.1)


def train_v9(epochs: int = 30, n_train: int = 512, seed: int = 0,
             batch_size: int = 64, lr: float = 2e-3,
             data_base: int = TRAIN_BASE,
             out_dir: Path | None = None) -> dict:
    torch.manual_seed(seed)
    frames_np, _, actions_np = make_interactive_sequences(
        n_train, seed=data_base)
    frames = torch.from_numpy(frames_np)
    actions = torch.from_numpy(actions_np)
    model = ActionJEPA(use_action=True)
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
        print(f"[v9] epoch {epoch + 1:2d}/{epochs}  "
              f"loss {tot_loss / n:.4f}  pred_loss {tot_pred / n:.4f}  "
              f"rollout_loss {tot_roll / n:.4f}", flush=True)
    wall = time.time() - start

    if out_dir is None:
        out_dir = ROOT / "artifacts" / "v9"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "variant": "v9",
                "use_action": True, "seed": seed,
                "data_base": data_base, "epochs": epochs,
                "n_train": n_train, "rollout_steps": ROLLOUT_STEPS,
                "rollout_weight": ROLLOUT_WEIGHT,
                "grad_clip_norm": GRAD_CLIP_NORM},
               out_dir / "model.pt")
    log = {"variant": "v9", "params": n_params, "epochs": epochs,
           "n_train": n_train, "data_base": data_base, "seed": seed,
           "rollout_steps": ROLLOUT_STEPS,
           "rollout_weight": ROLLOUT_WEIGHT,
           "grad_clip_norm": GRAD_CLIP_NORM,
           "train_wall_seconds": wall,
           "first_pred_loss": history[0]["pred_loss"],
           "final_pred_loss": history[-1]["pred_loss"],
           "first_rollout_loss": history[0]["rollout_loss"],
           "final_rollout_loss": history[-1]["rollout_loss"],
           "history": history}
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"[v9] params {n_params:,}  train wall time {wall:.1f}s  "
          f"pred_loss {history[0]['pred_loss']:.4f} -> "
          f"{history[-1]['pred_loss']:.4f}  "
          f"rollout_loss {history[0]['rollout_loss']:.4f} -> "
          f"{history[-1]['rollout_loss']:.4f}")
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-base", type=int, default=TRAIN_BASE)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    train_v9(epochs=args.epochs, n_train=args.n_train, seed=args.seed,
             data_base=args.data_base, out_dir=args.out_dir)
