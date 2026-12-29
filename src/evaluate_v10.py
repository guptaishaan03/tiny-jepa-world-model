"""v10 evaluation (S19): scale the gentle dose, examined.

Exams -- S17/S18's, identical protocols:
  (a) teacher-forced one-step MSE on test base 33000 (v10 next
      to v8 / v8-steady), overall and on push transitions;
  (b) rollout drift under true actions on the same test clips,
      curve A (K=8, the S17 protocol) and curve B (K=10, S18);
  (c) PRIMARY: the 128-episode open-loop planning exam from
      base 34000, run through src.evaluate_v8.planning_exam
      itself -- v10 alongside v8 and v8-steady, so the S17
      baselines (random 10/128, no-op 8/128, oracle 128/128)
      and the S17 models' own scores are reproduced as a
      harness check before any v10 number is believed;
  (d) SECONDARY (eval-only, no bars, S19.1): closed-loop MPC
      for v10 and v8-steady on the same episodes, candidate
      stream seed 44000 as in S18 (steady's S18 number,
      65/128, is a further reproduction check).

Failure anatomy: a per-episode pass over the same episodes
recording v10's outcome next to the S18 covariates -- how far
pure physics (no-op) lands from the goal, and how many pushes
the oracle's chosen sequence uses.

Writes results/v10_results.json. Checkpoints are read from
artifacts/v10/ and artifacts/v8/; nothing prior is modified.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .action_model import ActionJEPA
from .data import _initial_state, _step, render
from .evaluate_v8 import (drift_under_true_actions, load_model,
                          planning_exam, prediction_exam)
from .evaluate_v9 import drift_curve_k10, generate_episodes, mpc_exam
from .interactive import (N_ACTIONS, PLAN_BASE, TEST_BASE, VAL_BASE)
from .planner import (HORIZON, N_CANDIDATES, execute_and_score,
                      fit_position_probe, plan_learned, plan_oracle,
                      probe_r2)
from .train_v10 import EMB_DIM

ROOT = Path(__file__).resolve().parent.parent
N_EPISODES = 128
MPC_STREAM_SEED = 44000        # dedicated MPC candidate stream (S18.1)
BAR_PLAN_MIN_SUCCESSES_RANDOM = 20    # >= 2x the 10/128 baseline (S19.1)
BAR_PLAN_MIN_SUCCESSES_ORACLE = 64    # >= 50% of the 128/128 oracle (S19.1)
BAR_DRIFT_H8 = 0.65            # bar (ii), S19.1 (standing bar, S15.5)


def load_v10() -> ActionJEPA:
    ckpt = torch.load(ROOT / "artifacts" / "v10" / "model.pt",
                      weights_only=False)
    model = ActionJEPA(emb_dim=ckpt["emb_dim"],
                       use_action=ckpt["use_action"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def failure_anatomy(model: ActionJEPA, probe_predict,
                    episodes: list[dict]) -> dict:
    """Per-episode anatomy of v10's open-loop planning (the S18
    protocol, renamed for v10): outcome and final distance next
    to the no-op covariate (how much intervention the episode
    demanded) and the oracle covariate (pushes in the oracle's
    chosen sequence). Description only, no verdicts."""
    recs = []
    for ep in episodes:
        frames2 = render(np.stack([ep["state0"], ep["state1"]]))
        seq = plan_learned(model, probe_predict, frames2, ep["goal"],
                           ep["candidates"])
        ok, dist = execute_and_score(ep["state1"], seq, ep["goal"])
        noop_ok, noop_dist = execute_and_score(
            ep["state1"], np.zeros(HORIZON, dtype=np.int64), ep["goal"])
        oracle_seq = plan_oracle(ep["state1"], ep["goal"],
                                 ep["candidates"])
        recs.append({
            "success": bool(ok), "final_distance": float(dist),
            "noop_success": bool(noop_ok),
            "noop_final_distance": float(noop_dist),
            "oracle_pushes": int((oracle_seq != 0).sum()),
        })
    succ = np.array([r["success"] for r in recs])
    fdist = np.array([r["final_distance"] for r in recs])
    ndist = np.array([r["noop_final_distance"] for r in recs])
    opush = np.array([r["oracle_pushes"] for r in recs])
    fails = fdist[~succ]
    terc = np.quantile(ndist, [1 / 3, 2 / 3])
    by_tercile = []
    edges = [-np.inf, terc[0], terc[1], np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ndist > lo) & (ndist <= hi)
        by_tercile.append({
            "noop_distance_range": [float(max(lo, 0.0)), float(hi)],
            "n_episodes": int(m.sum()),
            "v10_successes": int(succ[m].sum()),
            "v10_success_rate": float(succ[m].mean()),
        })
    noop_solved = np.array([r["noop_success"] for r in recs])
    push_terc = np.quantile(opush, [1 / 3, 2 / 3])
    by_push = []
    pedges = [-np.inf, push_terc[0], push_terc[1], np.inf]
    for lo, hi in zip(pedges[:-1], pedges[1:]):
        m = (opush > lo) & (opush <= hi)
        by_push.append({
            "oracle_pushes_range": [float(max(lo, -1) + 1), float(hi)],
            "n_episodes": int(m.sum()),
            "v10_successes": int(succ[m].sum()),
            "v10_success_rate": float(succ[m].mean()),
        })
    return {
        "n_episodes": len(recs),
        "v10_successes": int(succ.sum()),
        "failure_final_distance": {
            "mean": float(fails.mean()),
            "median": float(np.median(fails)),
            "q25": float(np.quantile(fails, 0.25)),
            "q75": float(np.quantile(fails, 0.75)),
            "n_failures": int(len(fails)),
        },
        "by_noop_outcome": {
            "noop_already_succeeds": {
                "n_episodes": int(noop_solved.sum()),
                "v10_successes": int(succ[noop_solved].sum()),
                "v10_success_rate": float(succ[noop_solved].mean()),
            },
            "noop_fails": {
                "n_episodes": int((~noop_solved).sum()),
                "v10_successes": int(succ[~noop_solved].sum()),
                "v10_success_rate": float(succ[~noop_solved].mean()),
            },
        },
        "by_noop_distance_tercile": by_tercile,
        "by_oracle_push_tercile": by_push,
        "oracle_pushes": {
            "mean_in_v10_successes": float(opush[succ].mean()),
            "mean_in_v10_failures": float(opush[~succ].mean()),
        },
        "records": recs,
    }


def main() -> dict:
    t0 = time.time()
    v10 = load_v10()
    v8 = load_model("conditioned")
    steady = load_model("steady")
    v10_log = json.loads(
        (ROOT / "artifacts" / "v10" / "train_log.json").read_text())
    steady_log = json.loads(
        (ROOT / "artifacts" / "v8" / "steady" / "train_log.json")
        .read_text())
    s17 = json.loads((ROOT / "results" / "v8_results.json").read_text())
    s18 = json.loads((ROOT / "results" / "v9_results.json").read_text())

    pred = prediction_exam({"conditioned": v8, "steady": steady,
                            "v10": v10})
    drift_a = {name: drift_under_true_actions(m) for name, m in
               (("conditioned", v8), ("steady", steady), ("v10", v10))}
    drift_b = {name: drift_curve_k10(m) for name, m in
               (("conditioned", v8), ("steady", steady), ("v10", v10))}

    probes, probe_scores = {}, {}
    for name, m in (("conditioned", v8), ("steady", steady),
                    ("v10", v10)):
        probes[name], info = fit_position_probe(m)
        probe_scores[name] = probe_r2(m, probes[name], VAL_BASE)
        if name == "v10":
            probe_info_v10 = info

    plan = planning_exam({"conditioned": v8, "steady": steady,
                          "v10": v10}, probes)
    pl = plan["planners"]

    episodes = generate_episodes()
    anatomy = failure_anatomy(v10, probes["v10"], episodes)
    assert anatomy["v10_successes"] == pl["v10"]["successes"], (
        "anatomy pass disagrees with the primary planning exam: "
        f"{anatomy['v10_successes']} vs {pl['v10']['successes']}")

    mpc = mpc_exam({"v10": v10, "steady": steady},
                   {"v10": probes["v10"], "steady": probes["steady"]},
                   episodes)

    s17_planners = s17["planning_exam"]["planners"]
    s17_drift = s17["drift_under_true_actions"]
    reproduction = {
        "planning_vs_S17": {
            name: {"this_run": pl[name]["successes"],
                   "S17_published": s17_planners[name]["successes"]}
            for name in ("random", "noop", "oracle", "conditioned",
                         "steady")
        },
        "drift_curveA_h8_vs_S17": {
            name: {"this_run": drift_a[name]["h8_mse"],
                   "S17_published": s17_drift[name]["h8_mse"]}
            for name in ("conditioned", "steady")
        },
        "mpc_steady_vs_S18": {
            "this_run": mpc["steady"]["successes"],
            "S18_published":
                s18["mpc_secondary"]["steady"]["successes"],
        },
    }
    repro_ok = (
        all(v["this_run"] == v["S17_published"]
            for v in reproduction["planning_vs_S17"].values())
        and all(abs(v["this_run"] - v["S17_published"]) < 1e-9
                for v in
                reproduction["drift_curveA_h8_vs_S17"].values())
        and reproduction["mpc_steady_vs_S18"]["this_run"]
        == reproduction["mpc_steady_vs_S18"]["S18_published"])
    reproduction["all_match"] = bool(repro_ok)

    v10s = pl["v10"]["successes"]
    bars = {
        "i_planning": {
            "rule": "v10 open-loop successes >= 2x random baseline "
                    f"(>= {BAR_PLAN_MIN_SUCCESSES_RANDOM}/128 given "
                    "random = 10/128) AND >= 50% of oracle "
                    f"(>= {BAR_PLAN_MIN_SUCCESSES_ORACLE}/128 given "
                    "oracle = 128/128) (S19.1 = S17 bar (ii))",
            "v10_successes": int(v10s),
            "v10_rate": pl["v10"]["success_rate"],
            "random_successes": pl["random"]["successes"],
            "oracle_successes": pl["oracle"]["successes"],
            "pass_random": bool(
                v10s >= BAR_PLAN_MIN_SUCCESSES_RANDOM
                and pl["v10"]["success_rate"]
                >= 2.0 * pl["random"]["success_rate"]),
            "pass_oracle": bool(
                v10s >= BAR_PLAN_MIN_SUCCESSES_ORACLE
                and pl["v10"]["success_rate"]
                >= 0.5 * pl["oracle"]["success_rate"]),
        },
        "ii_drift_h8": {
            "rule": f"v10 drift under true actions at h=8 "
                    f"<= {BAR_DRIFT_H8} (curve A, test base 33000)",
            "v10_h8_mse": drift_a["v10"]["h8_mse"],
            "steady_h8_mse": drift_a["steady"]["h8_mse"],
            "pass": bool(drift_a["v10"]["h8_mse"] <= BAR_DRIFT_H8),
        },
    }
    bars["i_planning"]["pass"] = (bars["i_planning"]["pass_random"]
                                  and bars["i_planning"]["pass_oracle"])

    results = {
        "section": "S19 v10: scale the gentle dose",
        "config": {
            "scale_package": {
                "n_train": v10_log["n_train"],
                "emb_dim": EMB_DIM,
                "epochs": v10_log["epochs"],
                "optimiser_steps": v10_log["optimiser_steps"],
                "params": v10_log["params"],
            },
            "recipe": "v8-steady exactly: one-step + rollout "
                      "(K=4, w=0.3) + variance hinge, grad clip 1.0",
            "rollout_steps": 4, "rollout_weight": 0.3,
            "grad_clip_norm": 1.0,
            "horizon": HORIZON, "n_candidates": N_CANDIDATES,
            "n_episodes": N_EPISODES,
            "mpc_stream_seed": MPC_STREAM_SEED,
            "bases": {"train": 31000, "val": VAL_BASE,
                      "test": TEST_BASE, "plan": PLAN_BASE},
            "train_wall_seconds": v10_log["train_wall_seconds"],
            "steady_train_wall_seconds":
                steady_log["train_wall_seconds"],
            "final_pred_loss": v10_log["final_pred_loss"],
            "final_rollout_loss": v10_log["final_rollout_loss"],
        },
        "harness_reproduction": reproduction,
        "prediction_exam": pred,
        "drift_under_true_actions": {
            "curveA_K8_S17_protocol": drift_a,
            "curveB_K10": drift_b,
        },
        "probe_r2_on_validation": probe_scores,
        "probe_fit": {"v10": probe_info_v10},
        "planning_exam_primary": plan,
        "failure_anatomy": anatomy,
        "mpc_secondary": mpc,
        "bars": bars,
        "eval_wall_seconds": time.time() - t0,
    }
    out_path = ROOT / "results" / "v10_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps({
        "reproduction_all_match": repro_ok,
        "prediction": pred["models"],
        "drift_h8_curveA": {k: v["h8_mse"]
                            for k, v in drift_a.items()},
        "drift_h10_curveB": {k: v["h10_mse"]
                             for k, v in drift_b.items()},
        "planning_primary": {k: v["successes"]
                             for k, v in pl.items()},
        "mpc": {k: v["successes"] for k, v in mpc.items()},
        "bars": bars}, indent=2))
    print(f"wrote {out_path}  eval wall "
          f"{results['eval_wall_seconds']:.1f}s")
    return results


if __name__ == "__main__":
    main()
