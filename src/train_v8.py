"""Train the v8 models (S17): action-conditioned JEPA on the
interactive world.

Usage:  python -m src.train_v8 [--variant conditioned|steady|blind]
        python -m src.train_v8 --variant steady \
                --out-dir artifacts/v8/steady

Variants (pre-registered in S17.1, one configuration each):
  * conditioned -- ActionJEPA(use_action=True), one-step loss only
                    (the v2 recipe + the action channel);
  * steady       -- ActionJEPA(use_action=True), one-step + arm-C
                    rollout dose (K=4, weight 0.3); gradients clipped
                    to norm 1.0, as on the v4/arm-C path, because the
                    predictor is unrolled on its own predictions;
  * blind        -- ActionJEPA(use_action=False), the control: same
                    recipe as `conditioned`, but its predictor has
                    no action input at all.

Data: 512 random-policy interactive clips, generation base 31000
(S17.1). 30 epochs, Adam 2e-3, batch 64, seed 0 -- the v2 recipe.
Writes: <out-dir>/model.pt, <out-dir>/train_log.json
(default out-dir: artifacts/v8/<variant>).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .action_model import (ActionJEPA, action_jepa_loss,
                           action_jepa_rollout_loss)
from .interactive import TRAIN_BASE, make_interactive_sequences
from .model import count_parameters

ROOT = Path(__file__).resolve().parent.parent

VARIANTS = ("conditioned", "steady", "blind")
ROLLOUT_STEPS = 4        # arm-C dose (S17.1)
ROLLOUT_WEIGHT = 0.3


def train_v8(variant: str = "conditioned", epochs: int = 30,
             n_train: int = 512, seed: int = 0, batch_size: int = 64,
             lr: float = 2e-3, data_base: int = TRAIN_BASE,
             out_dir: Path | None = None) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, "
                         f"got {variant!r}")
    use_action = variant != "blind"
    rollout_steps = ROLLOUT_STEPS if variant == "steady" else 0
    torch.manual_seed(seed)
    frames_np, _, actions_np = make_interactive_sequences(
        n_train, seed=data_base)
    frames = torch.from_numpy(frames_np)
    actions = torch.from_numpy(actions_np)
    model = ActionJEPA(use_action=use_action)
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
            if rollout_steps > 0:
                loss, pred_loss, roll_loss, _ = \
                    action_jepa_rollout_loss(
                        model, batch_f, batch_a,
                        rollout_steps=rollout_steps,
                        rollout_weight=ROLLOUT_WEIGHT)
            else:
                loss, pred_loss, _ = action_jepa_loss(
                    model, batch_f, batch_a)
                roll_loss = torch.zeros(())
            opt.zero_grad()
            loss.backward()
            if rollout_steps > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss) * len(idx)
            tot_pred += float(pred_loss) * len(idx)
            tot_roll += float(roll_loss) * len(idx)
        entry = {"epoch": epoch + 1, "loss": tot_loss / n,
                 "pred_loss": tot_pred / n}
        if rollout_steps > 0:
            entry["rollout_loss"] = tot_roll / n
        history.append(entry)
        print(f"[{variant}] epoch {epoch + 1:2d}/{epochs}  "
              f"loss {tot_loss / n:.4f}  pred_loss {tot_pred / n:.4f}" +
              (f"  rollout_loss {tot_roll / n:.4f}"
               if rollout_steps > 0 else ""), flush=True)
    wall = time.time() - start

    if out_dir is None:
        out_dir = ROOT / "artifacts" / "v8" / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "variant": variant,
                "use_action": use_action, "seed": seed,
                "data_base": data_base, "epochs": epochs,
                "n_train": n_train, "rollout_steps": rollout_steps,
                "rollout_weight": ROLLOUT_WEIGHT if rollout_steps else None},
               out_dir / "model.pt")
    log = {"variant": variant, "params": n_params, "epochs": epochs,
           "n_train": n_train, "data_base": data_base, "seed": seed,
           "rollout_steps": rollout_steps,
           "rollout_weight": ROLLOUT_WEIGHT if rollout_steps else None,
           "grad_clip_norm": 1.0 if rollout_steps > 0 else None,
           "train_wall_seconds": wall,
           "first_pred_loss": history[0]["pred_loss"],
           "final_pred_loss": history[-1]["pred_loss"],
           "history": history}
    if rollout_steps > 0:
        log["first_rollout_loss"] = history[0]["rollout_loss"]
        log["final_rollout_loss"] = history[-1]["rollout_loss"]
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"[{variant}] params {n_params:,}  train wall time "
          f"{wall:.1f}s  pred_loss {history[0]['pred_loss']:.4f} -> "
          f"{history[-1]['pred_loss']:.4f}")
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="conditioned",
                    choices=VARIANTS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-base", type=int, default=TRAIN_BASE)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    train_v8(variant=args.variant, epochs=args.epochs,
             n_train=args.n_train, seed=args.seed,
             data_base=args.data_base, out_dir=args.out_dir)
