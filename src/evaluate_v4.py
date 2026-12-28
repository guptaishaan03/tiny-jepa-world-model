"""v4 evaluation: does rollout TRAINING shrink rollout drift?

The v4 model is the v2 architecture (context=2) trained with an added
K-step rollout loss (src.model.jepa_rollout_loss, src.train
--rollout-steps). It is scored with EXACTLY the v3 protocols, by calling
the same functions in src.evaluate_rollout (shared-start drift +
fixed-target detection, same splits/seeds), so every v4 number is
directly comparable to the v3 numbers for the v2 model. As a control,
the v2 checkpoint is re-run through the same path here and checked
against results/v3_results.json.

Two questions, kept separate on purpose:
  1. Drift/detection per horizon (the v3 protocols): did rollout
     training buy a longer useful imagination horizon?
  2. The standard v2 one-step evaluation (full-clip surprise, src.
     evaluate): what did it cost? A rollout loss could be gamed by
     embeddings that are easy to roll out but carry less physics
     (e.g. less velocity information), which would show up here as
     worse one-step AUC / reversal detection. Both answers are
     reported, whatever they are.

The untrained control is carried from results/v3_results.json (the
untrained model is identical: context=2, seed 999 -- it does not depend
on which trained checkpoint is being evaluated).

Usage:  python -m src.evaluate_v4
Writes: results/v4_results.json and prints the comparison tables.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .evaluate import build_split, summarise as summarise_onestep, surprises
from .evaluate_rollout import (HORIZONS, fixed_target_scores,
                               shared_start_errors, summarise_scores)
from .model import JEPA, count_parameters

ROOT = Path(__file__).resolve().parent.parent


def load_model(path: Path, context: int = 2) -> JEPA:
    ckpt = torch.load(path, weights_only=False)
    model = JEPA(context=context)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def rollout_block(model, val_frames, val_labels, test_frames, test_labels,
                  test_types) -> list:
    """v3 protocols for one model: per-horizon drift + fixed-target
    detection (thresholds from validation, via evaluate_rollout)."""
    val_roll, _ = shared_start_errors(model, val_frames)
    test_roll, test_tf = shared_start_errors(model, test_frames)
    val_fix = fixed_target_scores(model, val_frames)
    test_fix = fixed_target_scores(model, test_frames)
    out = []
    for h in HORIZONS:
        det = summarise_scores(val_fix[h], val_labels, test_fix[h],
                               test_labels, test_types)
        out.append({
            "horizon": h,
            "drift_shared_starts": {
                "rollout_mean_error_possible":
                    float(test_roll[test_labels == 0, h - 1].mean()),
                "rollout_mean_error_impossible":
                    float(test_roll[test_labels == 1, h - 1].mean()),
                "teacher_forced_mean_error_possible":
                    float(test_tf[test_labels == 0, h - 1].mean()),
                "teacher_forced_mean_error_impossible":
                    float(test_tf[test_labels == 1, h - 1].mean()),
            },
            "detection_fixed_targets": det,
        })
    return out


def main(v4_path: Path = ROOT / "artifacts" / "v4" / "model.pt",
         v2_path: Path = ROOT / "artifacts" / "v2" / "model.pt",
         results_path: Path = ROOT / "results" / "v4_results.json"):
    v4 = load_model(v4_path)
    v2 = load_model(v2_path)
    train_log = json.loads(
        (ROOT / "artifacts" / "v4" / "train_log.json").read_text())
    v3 = json.loads((ROOT / "results" / "v3_results.json").read_text())

    val_frames, val_labels, _ = build_split(64, 16, seed_base=2000)
    test_frames, test_labels, test_types = build_split(128, 32,
                                                      seed_base=3000)

    t0 = time.time()
    v4_roll = rollout_block(v4, val_frames, val_labels, test_frames,
                            test_labels, test_types)
    v2_roll = rollout_block(v2, val_frames, val_labels, test_frames,
                            test_labels, test_types)

    # Reproduction check: v2 model through THIS path vs v3_results.json.
    repro_diffs = []
    for mine, ref in zip(v2_roll, v3["horizons"]):
        for key in ("rollout_mean_error_possible",
                    "teacher_forced_mean_error_possible"):
            repro_diffs.append(abs(mine["drift_shared_starts"][key]
                                   - ref["drift_shared_starts"][key]))
        repro_diffs.append(abs(
            mine["detection_fixed_targets"]["auc"]
            - ref["detection_fixed_targets"]["auc"]))
    repro_max = float(max(repro_diffs))

    # Question 2: v2 one-step protocol on the v4 model.
    val_mean = surprises(v4, val_frames)
    test_mean = surprises(v4, test_frames)
    val_max = surprises(v4, val_frames, fn="surprise_max")
    test_max = surprises(v4, test_frames, fn="surprise_max")
    onestep = [
        summarise_onestep("trained_jepa", val_mean, val_labels,
                          test_mean, test_labels, test_types),
        summarise_onestep("trained_jepa_max", val_max, val_labels,
                          test_max, test_labels, test_types),
    ]
    eval_seconds = time.time() - t0

    untrained = {
        e["horizon"]: {
            "drift_rollout_mean_error_possible":
                e["drift_shared_starts"][
                    "untrained_rollout_mean_error_possible"],
            "detection_fixed_targets_auc":
                e["detection_fixed_targets"]["untrained_rollout"]["auc"],
        } for e in v3["horizons"]
    }

    results = {
        "version": "v4-rollout-training",
        "context": 2,
        "model_checkpoint": str(v4_path.relative_to(ROOT)),
        "params": count_parameters(v4),
        "training": {
            "objective": "v2 one-step loss + 1.0 * K-step rollout loss "
                         "(mean over horizons, stop-gradient targets) "
                         "+ variance hinge; gradient clipping to norm "
                         "1.0 on the rollout path (unclipped unrolled "
                         "gradients spiked in a probe run -- see "
                         "REPORT.md S10)",
            "rollout_steps_K": train_log["rollout_steps"],
            "rollout_weight": train_log["rollout_weight"],
            "epochs": train_log["epochs"],
            "n_train": train_log["n_train"],
            "seed": train_log["seed"],
            "train_wall_seconds": train_log["train_wall_seconds"],
            "first_pred_loss": train_log["first_pred_loss"],
            "final_pred_loss": train_log["final_pred_loss"],
            "first_rollout_loss": train_log.get("first_rollout_loss"),
            "final_rollout_loss": train_log.get("final_rollout_loss"),
        },
        "method": {
            "rollout_protocols": "identical to v3 -- this module calls "
                                 "src.evaluate_rollout's shared-start "
                                 "drift and fixed-target detection "
                                 "functions unchanged, on the same "
                                 "splits/seeds (val base 2000, test "
                                 "base 3000)",
            "onestep_protocol": "identical to v2 -- src.evaluate "
                                "full-clip surprise (mean primary, max "
                                "secondary), thresholds from validation "
                                "only",
            "untrained_control": "carried from results/v3_results.json "
                                 "(same untrained model: context=2, "
                                 "seed 999)",
            "hardware": f"{platform.machine()} CPU, torch threads="
                        f"{torch.get_num_threads()}, python "
                        f"{platform.python_version()}",
        },
        "eval_wall_seconds": eval_seconds,
        "v2_reproduction_check": {
            "description": "v2 checkpoint re-run through this module's "
                           "evaluation path vs results/v3_results.json "
                           "(drift errors + detection AUCs, all "
                           "horizons)",
            "max_abs_diff": repro_max,
        },
        "horizons_v4": v4_roll,
        "horizons_v2model_rerun": v2_roll,
        "untrained_control_from_v3": untrained,
        "onestep_v4": onestep,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2))

    print(f"eval wall time: {eval_seconds:.1f}s   v2 reproduction max "
          f"|diff| vs v3_results.json: {repro_max:.2e}")
    print("\nDrift (shared starts, possible clips): rollout error")
    print(f"{'horizon':>7} {'v3 (v2 model)':>13} {'v4':>8} "
          f"{'v4 TF err':>9} {'untrained':>9}")
    for e4, e3 in zip(v4_roll, v3["horizons"]):
        d4 = e4["drift_shared_starts"]
        d3 = e3["drift_shared_starts"]
        print(f"{e4['horizon']:>7} "
              f"{d3['rollout_mean_error_possible']:>13.4f} "
              f"{d4['rollout_mean_error_possible']:>8.4f} "
              f"{d4['teacher_forced_mean_error_possible']:>9.4f} "
              f"{d3['untrained_rollout_mean_error_possible']:>9.4f}")
    print("\nDetection (fixed targets 12-14):")
    print(f"{'horizon':>7} {'v3 AUC':>7} {'v4 AUC':>7} {'v4 detect':>9} "
          f"{'v4 false-al':>11}")
    for e4, e3 in zip(v4_roll, v3["horizons"]):
        det4 = e4["detection_fixed_targets"]
        det3 = e3["detection_fixed_targets"]
        print(f"{e4['horizon']:>7} {det3['auc']:>7.3f} {det4['auc']:>7.3f} "
              f"{det4['overall_impossible_detection_rate']:>9.3f} "
              f"{det4['false_alarm_rate_on_possible']:>11.3f}")
    print("\nOne-step (v2 protocol) on the v4 model:")
    for m in onestep:
        per = "  ".join(f"{k}:{v['detection_rate']:.2f}"
                        for k, v in m["per_type"].items())
        print(f"{m['model']:<16} AUC {m['auc']:.3f}  "
              f"detect {m['overall_impossible_detection_rate']:.3f}  "
              f"false-alarm {m['false_alarm_rate_on_possible']:.3f}  "
              f"{per}")
    return results


if __name__ == "__main__":
    main()
