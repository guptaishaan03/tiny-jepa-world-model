"""v3: multi-step rollout evaluation of the trained v2 model (context=2).

Question: how far ahead can the v2 model imagine the future? Starting from
TRUE frames only, the predictor is fed its own predicted embedding back as
context, recursively (free rollout -- it never sees a true future frame),
for horizons h in {1, 2, 4, 8}. One-step prediction is guessing the next
second; rollout is imagining a whole chain of seconds using only your own
guesses, so small errors pile up (drift). This module measures that.

Two protocols, each chosen so its comparison is controlled:

A. Drift curve (shared starts). Per-clip rollout error at horizon h,
   averaged over the SAME 7 start windows for every h (starts = the
   last-context-frame indices 1..7 of each 16-frame clip; horizon h
   targets frames start+h, at most frame 15). Teacher-forced error at the
   identical starts/targets (one-step prediction from the TRUE context,
   the ordinary v2 setting) is reported alongside: it has no compounding,
   so rollout-minus-teacher-forced isolates the cost of the model's own
   errors feeding back.

B. Detection (fixed targets). Can rollout error at horizon h still flag
   impossible clips? Every horizon is scored on predicting the SAME
   target frames (12, 13, 14 -- after every event frame, which fall in
   6..10), starting h steps earlier (start = target - h). Only the
   prediction distance changes across horizons, so the AUCs are
   comparable. (Scoring horizon h on targets start+h instead would move
   the scored window later as h grows, confounding horizon with how much
   of the event is inside the window; those numbers are still computed
   and stored, labelled secondary, for transparency.) Thresholds are
   chosen on the VALIDATION split only, as in v1/v2. An untrained v2
   model (seed 999) is run through both protocols as a chance control.

This is evaluation only: no training; the v2 checkpoint in artifacts/v2/
is used as-is. Splits identical to v1/v2 (validation seed base 2000,
test seed base 3000; test = 128 possible + 128 impossible, 32 per type).

Usage:  python -m src.evaluate_rollout
Writes: results/v3_results.json (default) and prints the tables.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .data import IMPOSSIBLE_TYPES
from .evaluate import build_split, surprises
from .metrics import accuracy_at, auc, best_threshold
from .model import JEPA, count_parameters

ROOT = Path(__file__).resolve().parent.parent
HORIZONS = (1, 2, 4, 8)
MAX_HORIZON = max(HORIZONS)
FIXED_TARGETS = (12, 13, 14)


def shared_start_errors(model: JEPA, frames: torch.Tensor, batch: int = 64):
    """(rollout_err, teacher_err), each (B, MAX_HORIZON) mean-over-starts
    MSE, starts shared across horizons (protocol A)."""
    roll_all, tf_all = [], []
    for i in range(0, frames.shape[0], batch):
        z = model.encode_sequence(frames[i:i + batch])
        r, tf = model.rollout_errors(z, MAX_HORIZON)
        roll_all.append(r.mean(dim=1).numpy())
        tf_all.append(tf.mean(dim=1).numpy())
    return np.concatenate(roll_all), np.concatenate(tf_all)


def fixed_target_scores(model: JEPA, frames: torch.Tensor, batch: int = 64):
    """Per-clip rollout error at each horizon for the FIXED target frames
    (protocol B): returns {horizon: (B,) mean error over FIXED_TARGETS}."""
    out = {h: [] for h in HORIZONS}
    for i in range(0, frames.shape[0], batch):
        z = model.encode_sequence(frames[i:i + batch])
        for h in HORIZONS:
            starts = [t - h for t in FIXED_TARGETS]
            r, _ = model.rollout_errors(z, h, start_indices=starts)
            out[h].append(r[:, :, h - 1].mean(dim=1).numpy())
    return {h: np.concatenate(v) for h, v in out.items()}


def summarise_scores(val_scores, val_labels, test_scores, test_labels,
                     test_types) -> dict:
    thr = best_threshold(val_scores, val_labels)
    pred = (test_scores > thr).astype(int)
    per_type = {}
    for kind in IMPOSSIBLE_TYPES:
        mask = test_types == kind
        per_type[kind] = {
            "mean_error": float(test_scores[mask].mean()),
            "detection_rate": float(pred[mask].mean()),
        }
    return {
        "auc": auc(test_scores, test_labels),
        "threshold_from_validation": float(thr),
        "val_accuracy_at_threshold": accuracy_at(val_scores, val_labels, thr),
        "test_accuracy": accuracy_at(test_scores, test_labels, thr),
        "mean_error_possible": float(test_scores[test_labels == 0].mean()),
        "mean_error_impossible": float(test_scores[test_labels == 1].mean()),
        "overall_impossible_detection_rate":
            float(pred[test_labels == 1].mean()),
        "false_alarm_rate_on_possible": float(pred[test_labels == 0].mean()),
        "per_type": per_type,
    }


def main(model_path: Path = ROOT / "artifacts" / "v2" / "model.pt",
         results_path: Path = ROOT / "results" / "v3_results.json",
         context: int = 2):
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
    val_roll, _ = shared_start_errors(model, val_frames)
    test_roll, test_tf = shared_start_errors(model, test_frames)
    test_untr_roll, _ = shared_start_errors(untrained, test_frames)
    val_fix = fixed_target_scores(model, val_frames)
    test_fix = fixed_target_scores(model, test_frames)
    val_fix_untr = fixed_target_scores(untrained, val_frames)
    test_fix_untr = fixed_target_scores(untrained, test_frames)
    eval_seconds = time.time() - t0

    # Cross-check: horizon-1 rollout over ALL starts must reproduce the
    # v2 one-step surprise exactly (a rollout of length 1 IS one-step
    # prediction from true context).
    v2_surprise = surprises(model, test_frames)
    z = model.encode_sequence(test_frames)
    r1_all, _ = model.rollout_errors(
        z, 1, start_indices=list(range(context - 1, z.shape[1] - 1)))
    cross_check = float(np.abs(
        r1_all.mean(dim=1).numpy()[:, 0] - v2_surprise).max())

    horizons_out = []
    for h in HORIZONS:
        entry = {"horizon": h}
        # Protocol A: drift (errors on possible clips are the headline;
        # impossible means stored for completeness).
        entry["drift_shared_starts"] = {
            "rollout_mean_error_possible":
                float(test_roll[test_labels == 0, h - 1].mean()),
            "rollout_mean_error_impossible":
                float(test_roll[test_labels == 1, h - 1].mean()),
            "teacher_forced_mean_error_possible":
                float(test_tf[test_labels == 0, h - 1].mean()),
            "teacher_forced_mean_error_impossible":
                float(test_tf[test_labels == 1, h - 1].mean()),
            "untrained_rollout_mean_error_possible":
                float(test_untr_roll[test_labels == 0, h - 1].mean()),
        }
        # Protocol B (primary detection): fixed targets.
        det = summarise_scores(val_fix[h], val_labels, test_fix[h],
                               test_labels, test_types)
        det["untrained_rollout"] = summarise_scores(
            val_fix_untr[h], val_labels, test_fix_untr[h],
            test_labels, test_types)
        entry["detection_fixed_targets"] = det
        # Secondary: detection from the shared-start scores (window moves
        # with h -- see module docstring; kept for transparency).
        entry["detection_shared_starts_secondary"] = summarise_scores(
            val_roll[:, h - 1], val_labels, test_roll[:, h - 1],
            test_labels, test_types)
        horizons_out.append(entry)

    results = {
        "version": "v3-rollout",
        "context": context,
        "model_checkpoint": str(model_path.relative_to(ROOT)),
        "params": count_parameters(model),
        "training": "none -- evaluation only, on the trained v2 checkpoint",
        "method": {
            "rollout": "starting from true embeddings of a `context`-frame "
                       "window, the predictor's own predicted embedding is "
                       "fed back as the newest context frame, recursively; "
                       "true future frames are never rollout inputs, only "
                       "scoring targets",
            "drift_protocol": "7 start windows per clip SHARED across "
                              "horizons (last-context-frame indices 1..7 "
                              "of each 16-frame clip); per-clip error at "
                              "horizon h = mean embedding MSE over starts",
            "teacher_forced": "prediction of the same target frames in "
                              "one step from the TRUE context window "
                              "ending just before each target (the v2 "
                              "one-step setting); no compounding, by "
                              "construction",
            "detection_protocol": "PRIMARY: fixed target frames "
                                  f"{list(FIXED_TARGETS)} for every "
                                  "horizon (all events, frames 6..10, are "
                                  "before them); start = target - horizon; "
                                  "per-clip score = mean rollout error "
                                  "over the 3 targets. SECONDARY "
                                  "(labelled): AUCs from the shared-start "
                                  "scores, whose scored window moves "
                                  "later as the horizon grows",
            "threshold": "per horizon, chosen to maximise accuracy on "
                         "the validation split only; test split never "
                         "used for tuning",
            "splits": "validation 64 possible + 64 impossible; test 128 "
                      "possible + 128 impossible (32 per type); identical "
                      "seeds to v1/v2 (bases 2000 / 3000)",
            "horizons": list(HORIZONS),
            "hardware": f"{platform.machine()} CPU, torch threads="
                        f"{torch.get_num_threads()}, python "
                        f"{platform.python_version()}",
        },
        "eval_wall_seconds": eval_seconds,
        "cross_check_max_abs_diff_h1_rollout_vs_v2_surprise": cross_check,
        "horizons": horizons_out,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2))

    print(f"eval wall time: {eval_seconds:.1f}s   cross-check |rollout h1 "
          f"- v2 surprise| max diff: {cross_check:.2e}")
    print("\nDrift (shared starts, possible clips):")
    print(f"{'horizon':>7} {'rollout err':>11} {'TF err':>8} {'untr err':>9}")
    for e in horizons_out:
        d = e["drift_shared_starts"]
        print(f"{e['horizon']:>7} {d['rollout_mean_error_possible']:>11.4f} "
              f"{d['teacher_forced_mean_error_possible']:>8.4f} "
              f"{d['untrained_rollout_mean_error_possible']:>9.4f}")
    print("\nDetection (fixed targets 12-14):")
    print(f"{'horizon':>7} {'AUC':>6} {'detect':>7} {'false-al':>9} "
          f"{'untr AUC':>8}  per-type detection")
    for e in horizons_out:
        det = e["detection_fixed_targets"]
        per = "  ".join(f"{k}:{v['detection_rate']:.2f}"
                        for k, v in det["per_type"].items())
        print(f"{e['horizon']:>7} {det['auc']:>6.3f} "
              f"{det['overall_impossible_detection_rate']:>7.3f} "
              f"{det['false_alarm_rate_on_possible']:>9.3f} "
              f"{det['untrained_rollout']['auc']:>8.3f}  {per}")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=Path,
                    default=ROOT / "artifacts" / "v2" / "model.pt")
    ap.add_argument("--results-path", type=Path,
                    default=ROOT / "results" / "v3_results.json")
    args = ap.parse_args()
    main(model_path=args.model_path, results_path=args.results_path)
