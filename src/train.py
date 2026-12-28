"""Train the tiny JEPA on POSSIBLE sequences only.

Usage:  python -m src.train [--epochs N] [--n-train N] [--seed S]
        python -m src.train --context 2 --out-dir artifacts/v2   (v2)
        python -m src.train --context 2 --rollout-steps 8 \
                --out-dir artifacts/v4                            (v4)
Writes: <out-dir>/model.pt, <out-dir>/train_log.json
        (default out-dir is artifacts/, the v1 location)

--rollout-steps K > 0 selects the v4 objective: the v2 one-step loss
plus a K-step rollout loss (see src.model.jepa_rollout_loss). K = 0 is
exactly the v1/v2 training path. On the rollout path only, gradients
are clipped to global norm 1.0: in a probe run the unrolled gradients
occasionally spiked (norm ~3500, rollout loss 1.0 -> 58.7 in one step)
because the predictor's own output feeds back K times; clipping bounds
that amplification without changing the objective. The v1/v2 path is
untouched (its one-step gradients never needed it).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import make_sequences
from .model import JEPA, count_parameters, jepa_loss, jepa_rollout_loss

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def train(epochs: int = 30, n_train: int = 512, seed: int = 0,
          batch_size: int = 64, lr: float = 2e-3, context: int = 1,
          rollout_steps: int = 0, rollout_weight: float = 1.0,
          out_dir: Path = ARTIFACTS) -> dict:
    torch.manual_seed(seed)
    frames_np, _ = make_sequences("possible", n_train, seed=1000 + seed)
    frames = torch.from_numpy(frames_np)
    model = JEPA(context=context)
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
            batch = frames[idx]
            if rollout_steps > 0:
                loss, pred_loss, roll_loss, _ = jepa_rollout_loss(
                    model, batch, rollout_steps=rollout_steps,
                    rollout_weight=rollout_weight)
            else:
                loss, pred_loss, _ = jepa_loss(model, batch)
                roll_loss = torch.zeros(())
            opt.zero_grad()
            loss.backward()
            if rollout_steps > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss) * len(idx)
            tot_pred += float(pred_loss) * len(idx)
            tot_roll += float(roll_loss) * len(idx)
        entry = {"epoch": epoch + 1,
                 "loss": tot_loss / n,
                 "pred_loss": tot_pred / n}
        if rollout_steps > 0:
            entry["rollout_loss"] = tot_roll / n
        history.append(entry)
        print(f"epoch {epoch + 1:2d}/{epochs}  loss {tot_loss / n:.4f}  "
              f"pred_loss {tot_pred / n:.4f}" +
              (f"  rollout_loss {tot_roll / n:.4f}"
               if rollout_steps > 0 else ""), flush=True)
    wall = time.time() - start

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "seed": seed,
                "epochs": epochs, "n_train": n_train, "context": context,
                "rollout_steps": rollout_steps,
                "rollout_weight": rollout_weight},
               out_dir / "model.pt")
    log = {"params": n_params, "epochs": epochs, "n_train": n_train,
           "context": context, "rollout_steps": rollout_steps,
           "rollout_weight": rollout_weight,
           "grad_clip_norm": 1.0 if rollout_steps > 0 else None,
           "seed": seed, "train_wall_seconds": wall,
           "first_pred_loss": history[0]["pred_loss"],
           "final_pred_loss": history[-1]["pred_loss"],
           "history": history}
    if rollout_steps > 0:
        log["first_rollout_loss"] = history[0]["rollout_loss"]
        log["final_rollout_loss"] = history[-1]["rollout_loss"]
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"params {n_params:,}  train wall time {wall:.1f}s  "
          f"pred_loss {history[0]['pred_loss']:.4f} -> "
          f"{history[-1]['pred_loss']:.4f}")
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--context", type=int, default=1,
                    help="frames of context for the predictor (1 = v1, 2 = v2)")
    ap.add_argument("--rollout-steps", type=int, default=0,
                    help="K > 0 adds the v4 K-step rollout loss (0 = v1/v2)")
    ap.add_argument("--rollout-weight", type=float, default=1.0,
                    help="weight of the rollout loss term (v4: 1.0)")
    ap.add_argument("--out-dir", type=Path, default=ARTIFACTS)
    args = ap.parse_args()
    train(epochs=args.epochs, n_train=args.n_train, seed=args.seed,
          context=args.context, rollout_steps=args.rollout_steps,
          rollout_weight=args.rollout_weight, out_dir=args.out_dir)
