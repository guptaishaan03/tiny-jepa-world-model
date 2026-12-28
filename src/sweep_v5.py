"""v5: the gentle-dose sweep -- is there a better point on the
sharpness/steadiness trade-off than the two endpoints?

v2 (dose zero: one-step training only) is sharp (AUC 0.986, reversal
0.91) but drifts (rollout error x44 by h=8). v4 (full dose: one-step +
1.0 x K=8 rollout loss) is steady (drift growth x6.8) but duller
(AUC 0.966, reversal 0.62). v5 asks whether a GENTLER dose of the same
rollout loss keeps most of the sharpness while still cutting drift.

PRE-REGISTRATION (written before any arm below was trained; the same
text is REPORT.md S12.1). Arms vary ONLY the training objective's
rollout term; architecture (context=2, 204,160 params), world,
splits/seeds (train 1000, val 2000, test 3000), 512 clips, 30 epochs,
Adam lr 2e-3, seed 0, and gradient clipping (norm 1.0, rollout path,
as in v4) are identical for every arm:

  endpoint v2: K=0 (no rollout loss)          [saved results, not retrained]
  endpoint v4: K=8, weight 1.0                [saved results, not retrained]
  arm A:       K=4, weight 1.0
  arm B:       K=8, weight 0.3
  arm C:       K=4, weight 0.3
  arm D:       K=8, weight 0.1   (declared in advance, before any run)

DECISION RULE (declared in advance): an arm is a BETTER TRADE-OFF
POINT than both endpoints iff BOTH hold on the test split:
  sharpness kept:  reversal detection >= 0.80 AND mean-surprise AUC
                   >= 0.975 (v2 protocol)
  drift cut:       h=8 rollout drift <= 0.65 AND drift growth
                   (h8/h1) <= x20 (v3 shared-start protocol)
If no arm satisfies both, the verdict is that the gentle dose does
not beat the trade-off and split-note (S11.6) is next. Arm selection
necessarily reads the reported test metrics (as in S8/S10); the sweep
varies training hyperparameters fixed in advance -- no threshold or
arm was tuned on test -- and a winner would still need a second seed
to be confirmed. Detection thresholds are from validation only.

Every arm is scored on the identical protocols:
  1. one-step v2 protocol (src.evaluate): AUC mean/max, per-type
     detection, overall detection, false alarms;
  2. v3 rollout protocols (src.evaluate_rollout via
     src.evaluate_v4.rollout_block): drift h=1/2/4/8 + growth,
     fixed-target detection AUC by horizon;
  3. X-ray wiring check (src.xray.probe_block): velocity probe R^2
     (vx, vy from the embedding difference) -- did the dose keep
     v2's velocity wiring readable?

Usage:  python -m src.sweep_v5 [--skip-train]
Writes: results/v5_sweep_results.json; checkpoints and train logs
        under artifacts/v5/<arm>/ (v1-v4 artifacts untouched).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .evaluate import build_split, summarise as summarise_onestep, surprises
from .evaluate_v4 import load_model, rollout_block
from .train import train
from .xray import possible_frames_and_states, probe_block

ROOT = Path(__file__).resolve().parent.parent

PREREGISTRATION = {
    "arms": [
        {"arm": "A", "rollout_steps_K": 4, "rollout_weight": 1.0},
        {"arm": "B", "rollout_steps_K": 8, "rollout_weight": 0.3},
        {"arm": "C", "rollout_steps_K": 4, "rollout_weight": 0.3},
        {"arm": "D", "rollout_steps_K": 8, "rollout_weight": 0.1},
    ],
    "decision_rule": {
        "reversal_min": 0.80,
        "mean_auc_min": 0.975,
        "drift_h8_max": 0.65,
        "drift_growth_max": 20.0,
        "statement": "an arm beats both endpoints iff reversal >= "
                     "0.80 AND mean AUC >= 0.975 AND h8 drift <= "
                     "0.65 AND drift growth (h8/h1) <= x20, all on "
                     "the test split under the v2/v3 protocols",
    },
    "fixed": "architecture context=2 (204,160 params); 512 train "
             "clips (seed base 1000), 30 epochs, Adam lr 2e-3, "
             "seed 0; gradient clipping norm 1.0 on the rollout "
             "path (as v4); splits val base 2000 / test base 3000; "
             "detection thresholds from validation only",
}


def check_decision_rule(sharpness: dict, drift: dict) -> dict:
    """Apply the pre-registered decision rule to one arm's headline
    numbers. sharpness: {mean_auc, reversal}; drift: {h1, h8}."""
    rule = PREREGISTRATION["decision_rule"]
    growth = drift["h8"] / drift["h1"]
    checks = {
        "reversal_ok": sharpness["reversal"] >= rule["reversal_min"],
        "mean_auc_ok": sharpness["mean_auc"] >= rule["mean_auc_min"],
        "drift_h8_ok": drift["h8"] <= rule["drift_h8_max"],
        "growth_ok": growth <= rule["drift_growth_max"],
    }
    return {"checks": checks, "drift_growth": growth,
            "beats_both_endpoints": all(checks.values())}


def evaluate_arm(model, val_frames, val_labels, test_frames,
                 test_labels, test_types, val_p, test_p) -> dict:
    """All three protocols for one trained model."""
    # 1. One-step v2 protocol.
    onestep = [
        summarise_onestep("trained_jepa",
                          surprises(model, val_frames), val_labels,
                          surprises(model, test_frames), test_labels,
                          test_types),
        summarise_onestep("trained_jepa_max",
                          surprises(model, val_frames, fn="surprise_max"),
                          val_labels,
                          surprises(model, test_frames, fn="surprise_max"),
                          test_labels, test_types),
    ]
    # 2. v3 rollout protocols (shared-start drift + fixed-target det).
    roll = rollout_block(model, val_frames, val_labels, test_frames,
                         test_labels, test_types)
    # 3. X-ray wiring check: velocity probe R^2 from embedding diff.
    z_fit = model.encode_sequence(val_p[0]).numpy()
    z_eval = model.encode_sequence(test_p[0]).numpy()
    probes = probe_block(model, z_fit, val_p[1], z_eval, test_p[1])
    vel_r2 = probes["velocity_from_embedding_difference"]["r2"]
    return {"onestep": onestep, "rollout": roll,
            "velocity_probe_r2": vel_r2}


def headline(arm_eval: dict) -> dict:
    """The decision-rule view of one arm's evaluation."""
    mean_row = arm_eval["onestep"][0]
    drift = {e["horizon"]: e["drift_shared_starts"]
             ["rollout_mean_error_possible"] for e in arm_eval["rollout"]}
    sharp = {"mean_auc": mean_row["auc"],
             "reversal": mean_row["per_type"]["reversal"]
             ["detection_rate"]}
    return {"sharpness": sharp,
            "drift_h1": drift[1], "drift_h8": drift[8],
            "decision": check_decision_rule(
                sharp, {"h1": drift[1], "h8": drift[8]})}


def endpoint(name: str) -> dict:
    """Re-report an endpoint (v2/v4) from its SAVED results -- the
    checkpoints are not retrained and not re-evaluated."""
    if name == "v2":
        one = json.loads((ROOT / "results" / "v2_results.json")
                         .read_text())["models"]
        roll_src = json.loads((ROOT / "results" / "v3_results.json")
                              .read_text())["horizons"]
        train_s = json.loads((ROOT / "results" / "v2_train_log.json")
                             .read_text())["train_wall_seconds"]
    else:
        v4 = json.loads((ROOT / "results" / "v4_results.json").read_text())
        one, roll_src, train_s = (v4["onestep_v4"], v4["horizons_v4"],
                                  v4["training"]["train_wall_seconds"])
    xray = json.loads((ROOT / "results" / "xray_results.json").read_text())
    vel = xray["checkpoints"][name]["probes"][
        "velocity_from_embedding_difference"]["r2"]
    roll = [{"horizon": e["horizon"],
             "drift_shared_starts": e["drift_shared_starts"],
             "detection_fixed_targets": e["detection_fixed_targets"]}
            for e in roll_src]
    ev = {"onestep": one, "rollout": roll, "velocity_probe_r2": vel}
    return {"name": name, "source": "saved results (not retrained)",
            "train_wall_seconds": train_s, "evaluation": ev,
            "headline": headline(ev)}


def main(skip_train: bool = False):
    torch.set_num_threads(4)
    val_frames, val_labels, _ = build_split(64, 16, seed_base=2000)
    test_frames, test_labels, test_types = build_split(128, 32,
                                                      seed_base=3000)
    val_p = possible_frames_and_states(64, 2000)
    test_p = possible_frames_and_states(128, 3000)

    arms_out = [endpoint("v2"), endpoint("v4")]
    for spec in PREREGISTRATION["arms"]:
        out_dir = ROOT / "artifacts" / "v5" / spec["arm"]
        if not skip_train:
            log = train(epochs=30, n_train=512, seed=0, context=2,
                        rollout_steps=spec["rollout_steps_K"],
                        rollout_weight=spec["rollout_weight"],
                        out_dir=out_dir)
        else:
            log = json.loads((out_dir / "train_log.json").read_text())
        model = load_model(out_dir / "model.pt")
        ev = evaluate_arm(model, val_frames, val_labels, test_frames,
                          test_labels, test_types, val_p, test_p)
        arms_out.append({
            "name": f"arm{spec['arm']}",
            "rollout_steps_K": spec["rollout_steps_K"],
            "rollout_weight": spec["rollout_weight"],
            "train_wall_seconds": log["train_wall_seconds"],
            "final_pred_loss": log["final_pred_loss"],
            "final_rollout_loss": log.get("final_rollout_loss"),
            "evaluation": ev, "headline": headline(ev),
        })
        h = arms_out[-1]["headline"]
        print(f"arm {spec['arm']} (K={spec['rollout_steps_K']}, "
              f"w={spec['rollout_weight']}): AUC "
              f"{h['sharpness']['mean_auc']:.3f}  reversal "
              f"{h['sharpness']['reversal']:.2f}  drift h8 "
              f"{h['drift_h8']:.3f}  growth x{h['decision']['drift_growth']:.1f}"
              f"  beats-both: {h['decision']['beats_both_endpoints']}",
              flush=True)

    winners = [a["name"] for a in arms_out[2:]
               if a["headline"]["decision"]["beats_both_endpoints"]]
    results = {
        "version": "v5-gentle-dose-sweep",
        "preregistration": PREREGISTRATION,
        "method": {
            "protocols": "identical to S8/S9/S10/S11 -- one-step v2 "
                         "protocol (src.evaluate), v3 shared-start "
                         "drift + fixed-target detection "
                         "(src.evaluate_rollout via "
                         "src.evaluate_v4.rollout_block), X-ray "
                         "velocity probes (src.xray.probe_block, "
                         "ridge alpha=1.0, fit on validation possible "
                         "clips, R^2 on test possible clips)",
            "endpoints": "v2 and v4 re-reported from their saved "
                         "results files; not retrained, not "
                         "re-evaluated",
            "arm_selection_caveat": "the sweep varies TRAINING "
                                    "hyperparameters fixed in "
                                    "advance; the decision rule "
                                    "reads the reported test metrics "
                                    "(as in S8/S10), so a winning "
                                    "arm is a promising point on the "
                                    "trade-off curve, not a proven "
                                    "optimum -- a second seed would "
                                    "be needed to confirm it",
            "hardware": f"{platform.machine()} CPU, torch threads="
                        f"{torch.get_num_threads()}, python "
                        f"{platform.python_version()}",
        },
        "arms": arms_out,
        "verdict": {
            "winners": winners,
            "statement": ("better trade-off point found: " +
                          ", ".join(winners)) if winners else
                         "no arm met the pre-registered rule: the "
                         "gentle dose does not beat the trade-off; "
                         "split-note (S11.6) is next",
        },
    }
    out_path = ROOT / "results" / "v5_sweep_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nverdict: {results['verdict']['statement']}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true",
                    help="reuse existing artifacts/v5/<arm> checkpoints")
    args = ap.parse_args()
    main(skip_train=args.skip_train)
