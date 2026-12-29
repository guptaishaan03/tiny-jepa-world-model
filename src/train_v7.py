"""Train v7: masked prediction (the real V-JEPA task) on POSSIBLE
sequences only.

Identical protocol to v2 training (src.train) except the task: 512
training clips (seed base 1000), 30 epochs, Adam lr 2e-3, batch 64,
seed 0. Per clip, one contiguous block of 3-6 frames is hidden and
the model predicts the hidden frames' embeddings from the visible
ones (src.masked). Masks are drawn from a dedicated generator seeded
once (seed 0) so the run is reproducible; they are resampled every
batch, so a clip is hidden differently each epoch.

Usage:  python -m src.train_v7
Writes: artifacts/v7/model.pt, artifacts/v7/train_log.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .data import make_sequences
from .masked import (MASK_MAX_LEN, MASK_MIN_LEN, MaskedJEPA,
                     masked_jepa_loss)
from .model import count_parameters

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "artifacts" / "v7"


def train(epochs: int = 30, n_train: int = 512, seed: int = 0,
          batch_size: int = 64, lr: float = 2e-3,
          data_base: int = 1000, out_dir: Path = OUT_DIR) -> dict:
    torch.manual_seed(seed)
    mask_gen = torch.Generator().manual_seed(seed)
    frames_np, _ = make_sequences("possible", n_train, seed=data_base)
    frames = torch.from_numpy(frames_np)
    model = MaskedJEPA()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_params = count_parameters(model)

    n = frames.shape[0]
    steps_per_epoch = (n + batch_size - 1) // batch_size
    history = []
    start = time.time()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        tot_loss = tot_pred = tot_var = 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * batch_size:(i + 1) * batch_size]
            batch = frames[idx]
            loss, pred_loss, var_loss = masked_jepa_loss(
                model, batch, generator=mask_gen)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss) * len(idx)
            tot_pred += float(pred_loss) * len(idx)
            tot_var += float(var_loss) * len(idx)
        history.append({"epoch": epoch + 1, "loss": tot_loss / n,
                        "pred_loss": tot_pred / n,
                        "var_loss": tot_var / n})
        print(f"epoch {epoch + 1:2d}/{epochs}  loss {tot_loss / n:.4f}  "
              f"pred_loss {tot_pred / n:.4f}  var_loss {tot_var / n:.4f}",
              flush=True)
    wall = time.time() - start

    # Collapse check on the training clips: per-dim embedding std.
    model.eval()
    with torch.no_grad():
        z = model.encode_sequence(frames)
    std = z.reshape(-1, z.shape[-1]).std(dim=0)
    emb_stats = {"per_dim_std_mean": float(std.mean()),
                 "per_dim_std_min": float(std.min()),
                 "per_dim_std_max": float(std.max()),
                 "n_dims_std_below_0.1": int((std < 0.1).sum())}

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "seed": seed,
                "data_base": data_base, "epochs": epochs,
                "n_train": n_train, "task": "masked",
                "mask_min_len": MASK_MIN_LEN, "mask_max_len": MASK_MAX_LEN},
               out_dir / "model.pt")
    log = {"params": n_params, "epochs": epochs, "n_train": n_train,
           "data_base": data_base, "seed": seed, "lr": lr,
           "batch_size": batch_size, "task": "masked_prediction",
           "mask": {"one_contiguous_block_per_clip": True,
                    "length_uniform": [MASK_MIN_LEN, MASK_MAX_LEN],
                    "start": "uniform over valid positions",
                    "resampled": "every batch (dedicated generator, "
                                 "seed 0)"},
           "train_wall_seconds": wall,
           "first_pred_loss": history[0]["pred_loss"],
           "final_pred_loss": history[-1]["pred_loss"],
           "embedding_std_on_train": emb_stats,
           "history": history}
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"params {n_params:,}  train wall time {wall:.1f}s  "
          f"pred_loss {history[0]['pred_loss']:.4f} -> "
          f"{history[-1]['pred_loss']:.4f}  "
          f"emb std mean {emb_stats['per_dim_std_mean']:.3f} "
          f"min {emb_stats['per_dim_std_min']:.3f}")
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-base", type=int, default=1000)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    train(epochs=args.epochs, n_train=args.n_train, seed=args.seed,
          data_base=args.data_base, out_dir=args.out_dir)
