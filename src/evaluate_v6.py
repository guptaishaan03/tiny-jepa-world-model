"""v6 evaluation: does the split note beat the sharpness/steadiness
trade-off?

PRE-REGISTRATION (written before the v6 model was trained; the same
text is REPORT.md S13.1). The X-ray (S11) found position/velocity
distributed and entangled over all 64 dims of the v2/v4 embedding, no
junk dims, and the two objectives fighting over the same lines; the
v5 sweep (S12) found no gentle dose that officially beat the
trade-off (arm C, K=4 w=0.3, was a near-miss). v6 is the structural
fix: the 64-d embedding is split BY CONSTRUCTION into two protected
32-d halves, each with its own predictor --

  * SHARP half (dims 0-31): one-step loss ONLY (the v2 recipe). No
    rollout gradient reaches the sharp head or the sharp predictor
    (by construction, and pinned by a gradient-isolation test).
  * STEADY half (dims 32-63): one-step loss + the arm-C rollout dose
    (K=4, weight 0.3, gradient clipping as in v4/v5).

One shared encoder trunk, two heads; variance hinge per half; total
embedding stays 64-d. World, splits/seeds (train 1000, val 2000,
test 3000), 512 clips, 30 epochs, Adam 2e-3, seed 0 -- all the v2
recipe. Detection thresholds from validation only.

DECISION RULE (declared in advance): v6 BEATS THE TRADE-OFF iff BOTH
sides hold on the test split --
  sharp side:  sharp-half one-step reversal detection >= 0.85 AND
               sharp-half mean-surprise AUC >= 0.975 (v2 protocol);
  steady side: steady-half rollout drift at h=8 <= 0.65 AND drift
               growth (h8/h1) <= x20 (v3 shared-start protocol).
If exactly one side holds, the verdict is a partial success naming
that side; if neither holds, v6 does not beat the trade-off. The
bars are not moved after the results are seen (the S12 discipline).

Exams (identical protocols to S8/S9/S10; endpoints v2, arm C and v4
are re-reported from their saved results, never retrained):
  1. SHARP exam   -- sharp-half surprise, one-step, v2 protocol.
  2. STEADY exam  -- steady-half rollout, v3 protocols.
  3. COMBINED exam -- full-64 one-step surprise + full-64 rollout,
     so v6 can also be compared head-to-head as a single model.
  4. X-ray wiring check per half (src.xray ridge probes): position
     and velocity R^2 read from each half of v6 -- and, as a control,
     from the first/last 32 dims of the (entangled) v2 embedding.

Usage:  python -m src.evaluate_v6
Writes: results/v6_results.json and prints the comparison tables.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .evaluate import build_split, summarise as summarise_onestep, surprises
from .evaluate_rollout import HORIZONS
from .evaluate_v4 import load_model as load_jepa, rollout_block
from .model import JEPA, SplitJEPA, count_parameters
from .xray import possible_frames_and_states, r2_score, ridge_fit

ROOT = Path(__file__).resolve().parent.parent

PREREGISTRATION = {
    "design": {
        "embedding": "64-d, split by construction: sharp = dims "
                     "0-31, steady = dims 32-63",
        "encoder": "one shared conv trunk + two heads (one per "
                   "half); variance hinge applied per half",
        "predictors": "one per half; each sees only its own half's "
                      "last two embeddings (context=2 within the "
                      "half)",
        "sharp_recipe": "one-step loss only (v2 recipe); no rollout "
                        "gradient reaches the sharp head/predictor",
        "steady_recipe": "one-step loss + rollout loss, arm-C dose "
                         "(K=4, weight 0.3), gradient clipping norm "
                         "1.0 as in v4/v5",
        "fixed": "world, splits/seeds (train 1000, val 2000, test "
                 "3000), 512 train clips, 30 epochs, Adam lr 2e-3, "
                 "seed 0; detection thresholds from validation only",
    },
    "decision_rule": {
        "sharp_reversal_min": 0.85,
        "sharp_mean_auc_min": 0.975,
        "steady_drift_h8_max": 0.65,
        "steady_growth_max": 20.0,
        "statement": "v6 beats the trade-off iff BOTH hold on the "
                     "test split: sharp-half reversal >= 0.85 AND "
                     "sharp-half mean AUC >= 0.975 (v2 protocol) "
                     "AND steady-half h8 drift <= 0.65 AND steady-"
                     "half drift growth (h8/h1) <= x20 (v3 "
                     "shared-start protocol). Exactly one side "
                     "holding is a partial success; the bars are "
                     "not moved after seeing results.",
    },
}


def check_decision_rule(sharp: dict, steady: dict) -> dict:
    """Apply the pre-registered rule. sharp: {mean_auc, reversal};
    steady: {drift_h1, drift_h8} (steady-half, shared-start)."""
    rule = PREREGISTRATION["decision_rule"]
    growth = steady["drift_h8"] / steady["drift_h1"]
    checks = {
        "sharp_reversal_ok": sharp["reversal"] >= rule["sharp_reversal_min"],
        "sharp_mean_auc_ok": sharp["mean_auc"] >= rule["sharp_mean_auc_min"],
        "steady_drift_h8_ok": steady["drift_h8"] <= rule["steady_drift_h8_max"],
        "steady_growth_ok": growth <= rule["steady_growth_max"],
    }
    sharp_ok = checks["sharp_reversal_ok"] and checks["sharp_mean_auc_ok"]
    steady_ok = checks["steady_drift_h8_ok"] and checks["steady_growth_ok"]
    if sharp_ok and steady_ok:
        verdict = "beats the trade-off"
    elif sharp_ok:
        verdict = "partial success: sharp side holds, steady side fails"
    elif steady_ok:
        verdict = "partial success: steady side holds, sharp side fails"
    else:
        verdict = "does not beat the trade-off: neither side holds"
    return {"checks": checks, "sharp_side_ok": sharp_ok,
            "steady_side_ok": steady_ok, "steady_drift_growth": growth,
            "verdict": verdict}


def load_split_model(path: Path) -> SplitJEPA:
    ckpt = torch.load(path, weights_only=False)
    model = SplitJEPA(context=2)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def probe_features(z_fit: np.ndarray, s_fit: np.ndarray,
                   z_eval: np.ndarray, s_eval: np.ndarray,
                   cols: slice) -> dict:
    """X-ray probes restricted to a subset of embedding dims.

    Position R^2: (x, y) from z_t[:, cols]; velocity R^2: (vx, vy)
    from (z_t - z_{t-1})[:, cols]. Ridge alpha=1.0, fit on the
    validation possible clips, R^2 on the test possible clips --
    exactly the S11 probe protocol, on fewer features.
    """
    Xf = z_fit.reshape(-1, z_fit.shape[-1])[:, cols]
    Xe = z_eval.reshape(-1, z_eval.shape[-1])[:, cols]
    Yf = s_fit.reshape(-1, 4)[:, :2]
    Ye = s_eval.reshape(-1, 4)[:, :2]
    fn, _ = ridge_fit(Xf, Yf)
    pos = r2_score(Ye, fn(Xe))
    Df = (z_fit[:, 1:] - z_fit[:, :-1]).reshape(-1, z_fit.shape[-1])[:, cols]
    De = (z_eval[:, 1:] - z_eval[:, :-1]).reshape(-1, z_eval.shape[-1])[:, cols]
    Vf = s_fit[:, 1:].reshape(-1, 4)[:, 2:]
    Ve = s_eval[:, 1:].reshape(-1, 4)[:, 2:]
    fn, _ = ridge_fit(Df, Vf)
    vel = r2_score(Ve, fn(De))
    return {"position_r2": {"x": float(pos[0]), "y": float(pos[1])},
            "velocity_r2": {"vx": float(vel[0]), "vy": float(vel[1])}}


def onestep_block(model, val_frames, val_labels, test_frames,
                  test_labels, test_types) -> list:
    """v2 one-step protocol for any surprise-shaped model/view."""
    return [
        summarise_onestep("trained_jepa",
                          surprises(model, val_frames), val_labels,
                          surprises(model, test_frames), test_labels,
                          test_types),
        summarise_onestep("trained_jepa_max",
                          surprises(model, val_frames, fn="surprise_max"),
                          val_labels,
                          surprises(model, test_frames,
                                    fn="surprise_max"),
                          test_labels, test_types),
    ]


def drift_by_horizon(roll_block: list) -> dict:
    return {e["horizon"]: e["drift_shared_starts"]
            ["rollout_mean_error_possible"] for e in roll_block}


def endpoints() -> dict:
    """Comparison endpoints from SAVED results (not retrained)."""
    v2_one = json.loads((ROOT / "results" / "v2_results.json")
                        .read_text())["models"]
    v3 = json.loads((ROOT / "results" / "v3_results.json").read_text())
    v4 = json.loads((ROOT / "results" / "v4_results.json").read_text())
    v5 = json.loads((ROOT / "results" / "v5_sweep_results.json")
                    .read_text())
    arm_c = next(a for a in v5["arms"] if a["name"] == "armC")
    return {
        "v2": {"source": "results/v2_results.json + v3_results.json",
               "onestep": v2_one, "rollout": v3["horizons"],
               "train_wall_seconds": json.loads(
                   (ROOT / "results" / "v2_train_log.json")
                   .read_text())["train_wall_seconds"]},
        "armC": {"source": "results/v5_sweep_results.json (arm C)",
                 "dose": {"rollout_steps_K": arm_c["rollout_steps_K"],
                          "rollout_weight": arm_c["rollout_weight"]},
                 "onestep": arm_c["evaluation"]["onestep"],
                 "rollout": arm_c["evaluation"]["rollout"],
                 "velocity_probe_r2": arm_c["evaluation"]
                 ["velocity_probe_r2"],
                 "train_wall_seconds": arm_c["train_wall_seconds"]},
        "v4": {"source": "results/v4_results.json",
               "onestep": v4["onestep_v4"], "rollout": v4["horizons_v4"],
               "train_wall_seconds": v4["training"]["train_wall_seconds"]},
        "untrained_rollout_from_v3": v3["horizons"],
    }


def main(v6_dir: Path = ROOT / "artifacts" / "v6",
         results_path: Path = ROOT / "results" / "v6_results.json"):
    torch.set_num_threads(4)
    model = load_split_model(v6_dir / "model.pt")
    train_log = json.loads((v6_dir / "train_log.json").read_text())
    v2 = load_jepa(ROOT / "artifacts" / "v2" / "model.pt")

    val_frames, val_labels, _ = build_split(64, 16, seed_base=2000)
    test_frames, test_labels, test_types = build_split(128, 32,
                                                      seed_base=3000)
    val_p = possible_frames_and_states(64, 2000)
    test_p = possible_frames_and_states(128, 3000)

    t0 = time.time()
    sharp_view = model.half_view("sharp")
    steady_view = model.half_view("steady")

    # 1. SHARP exam: sharp-half surprise, one-step, v2 protocol.
    sharp_one = onestep_block(sharp_view, val_frames, val_labels,
                              test_frames, test_labels, test_types)
    # 2. STEADY exam: steady-half rollout, v3 protocols.
    steady_roll = rollout_block(steady_view, val_frames, val_labels,
                                test_frames, test_labels, test_types)
    # 3. COMBINED exam: full-64 one-step + full-64 rollout.
    combined_one = onestep_block(model, val_frames, val_labels,
                                 test_frames, test_labels, test_types)
    combined_roll = rollout_block(model, val_frames, val_labels,
                                  test_frames, test_labels, test_types)
    # 4. Per-half probes: v6 halves, and v2's arbitrary halves as the
    # entangled control.
    z6_fit = model.encode_sequence(val_p[0]).numpy()
    z6_eval = model.encode_sequence(test_p[0]).numpy()
    z2_fit = v2.encode_sequence(val_p[0]).numpy()
    z2_eval = v2.encode_sequence(test_p[0]).numpy()
    probes = {
        "v6_sharp_half_dims0_31": probe_features(
            z6_fit, val_p[1], z6_eval, test_p[1], slice(0, 32)),
        "v6_steady_half_dims32_63": probe_features(
            z6_fit, val_p[1], z6_eval, test_p[1], slice(32, 64)),
        "v6_full_64": probe_features(
            z6_fit, val_p[1], z6_eval, test_p[1], slice(0, 64)),
        "v2_control_first32": probe_features(
            z2_fit, val_p[1], z2_eval, test_p[1], slice(0, 32)),
        "v2_control_last32": probe_features(
            z2_fit, val_p[1], z2_eval, test_p[1], slice(32, 64)),
        "v2_control_full_64": probe_features(
            z2_fit, val_p[1], z2_eval, test_p[1], slice(0, 64)),
    }
    eval_seconds = time.time() - t0

    sharp_head = {"mean_auc": sharp_one[0]["auc"],
                  "reversal": sharp_one[0]["per_type"]["reversal"]
                  ["detection_rate"]}
    s_drift = drift_by_horizon(steady_roll)
    steady_head = {"drift_h1": s_drift[1], "drift_h8": s_drift[8]}
    decision = check_decision_rule(sharp_head, steady_head)

    results = {
        "version": "v6-split-note",
        "preregistration": PREREGISTRATION,
        "model_checkpoint": str((v6_dir / "model.pt").relative_to(ROOT)),
        "params": count_parameters(model),
        "training": {
            "recipe": "shared trunk; sharp half one-step only; steady "
                      "half one-step + rollout (arm-C dose)",
            "rollout_steps_K": train_log["rollout_steps"],
            "rollout_weight": train_log["rollout_weight"],
            "epochs": train_log["epochs"],
            "n_train": train_log["n_train"],
            "seed": train_log["seed"],
            "grad_clip_norm": train_log["grad_clip_norm"],
            "train_wall_seconds": train_log["train_wall_seconds"],
            "first_pred_loss": train_log["first_pred_loss"],
            "final_pred_loss": train_log["final_pred_loss"],
            "first_pred_loss_sharp": train_log.get("first_pred_loss_sharp"),
            "final_pred_loss_sharp": train_log.get("final_pred_loss_sharp"),
            "first_pred_loss_steady": train_log.get("first_pred_loss_steady"),
            "final_pred_loss_steady": train_log.get("final_pred_loss_steady"),
            "first_rollout_loss_steady": train_log.get("first_rollout_loss"),
            "final_rollout_loss_steady": train_log.get("final_rollout_loss"),
        },
        "method": {
            "sharp_exam": "sharp-half (dims 0-31) one-step surprise "
                          "with the sharp predictor; v2 protocol "
                          "(src.evaluate summarise), thresholds from "
                          "validation only",
            "steady_exam": "steady-half (dims 32-63) rollout with "
                           "the steady predictor; v3 protocols via "
                           "src.evaluate_v4.rollout_block (shared-"
                           "start drift + fixed-target detection)",
            "combined_exam": "full-64 one-step surprise (both half "
                             "predictions concatenated) and full-64 "
                             "rollout, same protocols",
            "probes": "S11 X-ray ridge probes (alpha=1.0, fit on "
                      "validation possible clips, R^2 on test "
                      "possible clips) restricted to each half's "
                      "dims; v2's first/last 32 dims as the "
                      "entangled control",
            "endpoints": "v2, arm C, v4 re-reported from their "
                         "saved results files; not retrained",
            "hardware": f"{platform.machine()} CPU, torch threads="
                        f"{torch.get_num_threads()}, python "
                        f"{platform.python_version()}",
        },
        "eval_wall_seconds": eval_seconds,
        "sharp_exam_onestep": sharp_one,
        "steady_exam_rollout": steady_roll,
        "combined_onestep": combined_one,
        "combined_rollout": combined_roll,
        "probes_per_half": probes,
        "endpoints": endpoints(),
        "decision": {
            "sharp_headline": sharp_head,
            "steady_headline": steady_head,
            **decision,
        },
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2))

    # Console summary.
    def det_auc(roll, h):
        e = next(x for x in roll if x["horizon"] == h)
        return e["detection_fixed_targets"]["auc"]

    print(f"params: {results['params']:,}   eval wall time: "
          f"{eval_seconds:.1f}s   train wall time: "
          f"{train_log['train_wall_seconds']:.1f}s")
    print("\nSHARP exam (sharp half, one-step, v2 protocol):")
    for m in sharp_one:
        per = "  ".join(f"{k}:{v['detection_rate']:.2f}"
                        for k, v in m["per_type"].items())
        print(f"  {m['model']:<16} AUC {m['auc']:.3f}  detect "
              f"{m['overall_impossible_detection_rate']:.3f}  "
              f"false-alarm {m['false_alarm_rate_on_possible']:.3f}  "
              f"{per}")
    print("\nSTEADY exam (steady half, rollout, v3 protocols):")
    print(f"  {'horizon':>7} {'drift':>8} {'det AUC':>8} {'detect':>7} "
          f"{'false-al':>9}")
    for e in steady_roll:
        d = e["detection_fixed_targets"]
        print(f"  {e['horizon']:>7} "
              f"{e['drift_shared_starts']['rollout_mean_error_possible']:>8.4f} "
              f"{d['auc']:>8.3f} "
              f"{d['overall_impossible_detection_rate']:>7.3f} "
              f"{d['false_alarm_rate_on_possible']:>9.3f}")
    print(f"  steady drift growth h8/h1: x{decision['steady_drift_growth']:.1f}")
    print("\nCOMBINED exam (full 64-d):")
    for m in combined_one:
        print(f"  one-step {m['model']:<16} AUC {m['auc']:.3f}  "
              f"reversal "
              f"{m['per_type']['reversal']['detection_rate']:.2f}  "
              f"detect {m['overall_impossible_detection_rate']:.3f}  "
              f"false-alarm {m['false_alarm_rate_on_possible']:.3f}")
    c_drift = drift_by_horizon(combined_roll)
    print("  rollout drift: " + "  ".join(
        f"h{h} {c_drift[h]:.4f}" for h in HORIZONS) +
        f"   growth x{c_drift[8] / c_drift[1]:.1f}")
    print("  rollout detection AUC: " + "  ".join(
        f"h{h} {det_auc(combined_roll, h):.3f}" for h in HORIZONS))
    print("\nProbes per half (R^2):")
    for name, p in probes.items():
        print(f"  {name:<26} pos x {p['position_r2']['x']:.3f}  "
              f"y {p['position_r2']['y']:.3f}   vel vx "
              f"{p['velocity_r2']['vx']:.3f}  vy {p['velocity_r2']['vy']:.3f}")
    print(f"\nDECISION (pre-registered rule): {decision['verdict']}")
    print(f"  checks: {decision['checks']}")
    return results


if __name__ == "__main__":
    main()
