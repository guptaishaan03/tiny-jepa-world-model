"""Evaluate impossible-event detection on held-out data.

Splits (all seeds disjoint from training):
  validation: 64 possible + 64 impossible (16 per type) -- threshold chosen here
  test:       128 possible + 128 impossible (32 per type) -- reported numbers

Models scored on identical data:
  * trained JEPA    -- surprise = embedding prediction error
  * untrained JEPA  -- same architecture, random weights (seed 999)
  * pixel baseline  -- surprise = consecutive-frame pixel MSE (copy predictor)

Usage:  python -m src.evaluate [--context 2]
               [--model-path artifacts/v2/model.pt]
               [--results-path artifacts/v2/results.json]
Writes: results JSON (default artifacts/results.json) and prints the table.
The untrained baseline always uses the SAME context as the trained model,
so v1 and v2 each get their own like-for-like random-weights baseline.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .data import IMPOSSIBLE_TYPES, make_sequences
from .metrics import accuracy_at, auc, best_threshold
from .model import JEPA, count_parameters, pixel_surprise

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def build_split(n_possible: int, per_type: int, seed_base: int):
    """Return (frames tensor, labels, type_names) balanced possible/impossible."""
    frames_list, labels, types = [], [], []
    fp, _ = make_sequences("possible", n_possible, seed=seed_base)
    frames_list.append(fp)
    labels += [0] * n_possible
    types += ["possible"] * n_possible
    for i, kind in enumerate(IMPOSSIBLE_TYPES):
        fi, _ = make_sequences(kind, per_type, seed=seed_base + 100 + i)
        frames_list.append(fi)
        labels += [1] * per_type
        types += [kind] * per_type
    frames = torch.from_numpy(np.concatenate(frames_list, axis=0))
    return frames, np.array(labels), np.array(types)


def surprises(model: JEPA, frames: torch.Tensor, batch: int = 128,
              fn: str = "surprise") -> np.ndarray:
    out = []
    for i in range(0, frames.shape[0], batch):
        out.append(getattr(model, fn)(frames[i:i + batch]).numpy())
    return np.concatenate(out)


def score_all(model: JEPA, frames: torch.Tensor) -> dict:
    return {
        "trained_jepa": surprises(model, frames),
        "pixel": torch.cat([pixel_surprise(frames[i:i + 128])
                            for i in range(0, frames.shape[0], 128)]).numpy(),
    }


def summarise(name: str, val_scores, val_labels, test_scores, test_labels,
              test_types) -> dict:
    thr = best_threshold(val_scores, val_labels)
    pred = (test_scores > thr).astype(int)
    per_type = {}
    for kind in IMPOSSIBLE_TYPES:
        mask = test_types == kind
        per_type[kind] = {
            "mean_surprise": float(test_scores[mask].mean()),
            "detection_rate": float(pred[mask].mean()),
        }
    return {
        "model": name,
        "auc": auc(test_scores, test_labels),
        "threshold_from_validation": float(thr),
        "val_accuracy_at_threshold": accuracy_at(val_scores, val_labels, thr),
        "test_accuracy": accuracy_at(test_scores, test_labels, thr),
        "mean_surprise_possible": float(test_scores[test_labels == 0].mean()),
        "mean_surprise_impossible": float(test_scores[test_labels == 1].mean()),
        "overall_impossible_detection_rate": float(pred[test_labels == 1].mean()),
        "false_alarm_rate_on_possible": float(pred[test_labels == 0].mean()),
        "per_type": per_type,
    }


def main(context: int = 1, model_path: Path = ARTIFACTS / "model.pt",
         results_path: Path = ARTIFACTS / "results.json"):
    ckpt = torch.load(model_path, weights_only=False)
    model = JEPA(context=context)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    torch.manual_seed(999)
    untrained = JEPA(context=context)
    untrained.eval()

    val_frames, val_labels, _ = build_split(64, 16, seed_base=2000)
    test_frames, test_labels, test_types = build_split(128, 32, seed_base=3000)

    t0 = time.time()
    val_trained = score_all(model, val_frames)
    test_trained = score_all(model, test_frames)
    val_untr = surprises(untrained, val_frames)
    test_untr = surprises(untrained, test_frames)
    val_max = surprises(model, val_frames, fn="surprise_max")
    test_max = surprises(model, test_frames, fn="surprise_max")
    eval_seconds = time.time() - t0

    results = {
        "context": context,
        "method": {
            "surprise": "per-sequence prediction error (embedding MSE for "
                        "JEPA, pixel MSE for the copy baseline). Primary "
                        "scorer trained_jepa uses the MEAN over predicted "
                        "frames; trained_jepa_max is a secondary scorer "
                        "using the worst single prediction. With context=c "
                        "each sequence contributes T-c predictions (the "
                        "first c frames are context, never predicted)",
            "threshold": "chosen to maximise accuracy on the validation "
                         "split only; test split never used for tuning",
            "splits": "validation 64 possible + 64 impossible; "
                      "test 128 possible + 128 impossible (32 per type); "
                      "all generation seeds disjoint from training (1000)",
            "hardware": f"{platform.machine()} CPU, torch threads="
                        f"{torch.get_num_threads()}, python "
                        f"{platform.python_version()}",
        },
        "params": count_parameters(model),
        "eval_wall_seconds": eval_seconds,
        "models": [
            summarise("trained_jepa", val_trained["trained_jepa"], val_labels,
                      test_trained["trained_jepa"], test_labels, test_types),
            summarise("trained_jepa_max", val_max, val_labels,
                      test_max, test_labels, test_types),
            summarise("untrained_jepa", val_untr, val_labels,
                      test_untr, test_labels, test_types),
            summarise("pixel_baseline", val_trained["pixel"], val_labels,
                      test_trained["pixel"], test_labels, test_types),
        ],
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2))

    print(f"params: {results['params']:,}   eval wall time: {eval_seconds:.1f}s")
    print(f"{'model':<16} {'AUC':>6} {'acc':>6} {'detect':>7} "
          f"{'false-alarm':>11}  per-type detection")
    for m in results["models"]:
        per = "  ".join(f"{k}:{v['detection_rate']:.2f}"
                        for k, v in m["per_type"].items())
        print(f"{m['model']:<16} {m['auc']:6.3f} {m['test_accuracy']:6.3f} "
              f"{m['overall_impossible_detection_rate']:7.3f} "
              f"{m['false_alarm_rate_on_possible']:11.3f}  {per}")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int, default=1)
    ap.add_argument("--model-path", type=Path, default=ARTIFACTS / "model.pt")
    ap.add_argument("--results-path", type=Path,
                    default=ARTIFACTS / "results.json")
    args = ap.parse_args()
    main(context=args.context, model_path=args.model_path,
         results_path=args.results_path)
