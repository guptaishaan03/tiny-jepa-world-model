"""Train the tiny JEPA on POSSIBLE sequences only.

Usage:  python -m src.train [--epochs N] [--n-train N] [--seed S]
        python -m src.train --context 2 --out-dir artifacts/v2   (v2)
Writes: <out-dir>/model.pt, <out-dir>/train_log.json
        (default out-dir is artifacts/, the v1 location)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import make_sequences
from .model import JEPA, count_parameters, jepa_loss

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def train(epochs: int = 30, n_train: int = 512, seed: int = 0,
          batch_size: int = 64, lr: float = 2e-3, context: int = 1,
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
        tot_loss = tot_pred = 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * batch_size:(i + 1) * batch_size]
            batch = frames[idx]
            loss, pred_loss, _ = jepa_loss(model, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss) * len(idx)
            tot_pred += float(pred_loss) * len(idx)
        history.append({"epoch": epoch + 1,
                        "loss": tot_loss / n,
                        "pred_loss": tot_pred / n})
        print(f"epoch {epoch + 1:2d}/{epochs}  loss {tot_loss / n:.4f}  "
              f"pred_loss {tot_pred / n:.4f}", flush=True)
    wall = time.time() - start

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "seed": seed,
                "epochs": epochs, "n_train": n_train, "context": context},
               out_dir / "model.pt")
    log = {"params": n_params, "epochs": epochs, "n_train": n_train,
           "context": context,
           "seed": seed, "train_wall_seconds": wall,
           "first_pred_loss": history[0]["pred_loss"],
           "final_pred_loss": history[-1]["pred_loss"],
           "history": history}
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
    ap.add_argument("--out-dir", type=Path, default=ARTIFACTS)
    args = ap.parse_args()
    train(epochs=args.epochs, n_train=args.n_train, seed=args.seed,
          context=args.context, out_dir=args.out_dir)
