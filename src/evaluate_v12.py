"""v12 evaluation (S21): the committee, examined.

Order of operations (S21.1): the harness first reproduces the
published record through the shared code -- S17's baselines
and models, S18's MPC, S19's v10, S20's v11, planning counts
and drift h8 -- and only then is any v12 number believed.

Exams:
  (a) REPRODUCTION: src.evaluate_v8.planning_exam over
      {v8, v8-steady, v10, v11} on the same 128 episodes,
      drift under true actions (curve A) for the same four,
      and closed-loop MPC for {v8-steady, v10, v11} -- all
      compared against results/v8_results.json,
      results/v9_results.json, results/v10_results.json and
      results/v11_results.json.
  (b) COMMITTEE EXAM (primary): the same 128 episodes from
      src.evaluate_v9.generate_episodes (episode-for-episode
      the S17 stream). Per episode, every member's decoded
      final positions for all 256 shared candidates are
      computed ONCE; from that single position stack come
      each member's solo choice, the committee-mean choice
      (lam = 0, the S21.1 control) and the pre-registered
      committee choice (lam = PENALTY_LAMBDA = 1.0). Member
      0's solo count from this pass must equal the
      reproduction pass's v10 count (39/128) -- the two
      passes share no planner code beyond the rollout.
  (c) DIAGNOSTIC (no bar): the lam = 1.0 planner's chosen
      disagreement in its successes vs its failures, and
      the free-episode count (of the 8 episodes the no-op
      sequence already solves, how many each planner
      spoils; v10 spoiled 5 -- S19/S20).

Bar (S21.1 = S17 bar (ii), unmoved): the ensemble
(lam = 1.0) open-loop success is >= 2x the random baseline
AND >= 50% of the oracle. Writes results/v12_results.json.
Checkpoints are read from artifacts/v12/, artifacts/v10/,
artifacts/v11/ and artifacts/v8/; nothing prior is modified
(member 0's checkpoint sha256 is recorded before and after
the run and must not change).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .data import render
from .ensemble import (MEMBER0_CHECKPOINT, PENALTY_LAMBDA,
                       checkpoint_sha256, committee_positions,
                       disagreement, ensemble_scores,
                       fit_member_probes, load_committee)
from .evaluate_v10 import load_v10
from .evaluate_v11 import load_v11
from .evaluate_v8 import (drift_under_true_actions, load_model,
                          planning_exam)
from .evaluate_v9 import generate_episodes, mpc_exam
from .interactive import VAL_BASE
from .planner import (HORIZON, N_CANDIDATES, execute_and_score,
                      fit_position_probe, probe_r2)

ROOT = Path(__file__).resolve().parent.parent
N_EPISODES = 128
MEMBER0_SHA256_S21_1 = (
    "e003b46c55dc9ff3c6904ecfd2870de66ec42e1e4a9929c420a66cc68903860d")
BAR_PLAN_MIN_SUCCESSES_RANDOM = 20    # >= 2x the 10/128 baseline
BAR_PLAN_MIN_SUCCESSES_ORACLE = 64    # >= 50% of the 128/128 oracle


def _planner_stats(outcomes: list[tuple[bool, float]]) -> dict:
    succ = sum(int(ok) for ok, _ in outcomes)
    fd = np.array([d for _, d in outcomes])
    ffd = np.array([d for ok, d in outcomes if not ok])
    return {
        "successes": int(succ),
        "success_rate": succ / len(outcomes),
        "mean_final_distance": float(fd.mean()),
        "median_final_distance": float(np.median(fd)),
        "failure_mean_final_distance":
            float(ffd.mean()) if len(ffd) else None,
        "failure_median_final_distance":
            float(np.median(ffd)) if len(ffd) else None,
        "n_failures": int(len(ffd)),
    }


def committee_exam(models: list, probes: list,
                   episodes: list[dict]) -> dict:
    """The S21 primary exam + diagnostic over the shared
    episodes. One position stack per episode feeds the solo,
    lam = 0 and lam = 1.0 choices, so the three planners
    differ ONLY in their scoring rule."""
    names = ["member0", "member1", "member2",
             "ensemble_lambda0", "ensemble_lambda1"]
    outcomes = {k: [] for k in names}
    records = []
    for ep in episodes:
        frames2 = render(np.stack([ep["state0"], ep["state1"]]))
        positions = committee_positions(models, probes, frames2,
                                        ep["candidates"])
        dists = np.linalg.norm(positions - ep["goal"], axis=-1)
        disag = disagreement(positions)
        chosen = {}
        for m in range(len(models)):
            chosen[f"member{m}"] = int(np.argmin(dists[m]))
        for name, lam in (("ensemble_lambda0", 0.0),
                          ("ensemble_lambda1", PENALTY_LAMBDA)):
            scores = ensemble_scores(positions, ep["goal"], lam)
            chosen[name] = int(np.argmin(scores))
        noop_ok, _ = execute_and_score(
            ep["state1"], np.zeros(HORIZON, dtype=np.int64),
            ep["goal"])
        rec = {"noop_success": bool(noop_ok), "planners": {}}
        for name in names:
            j = chosen[name]
            ok, fd = execute_and_score(ep["state1"],
                                       ep["candidates"][j],
                                       ep["goal"])
            outcomes[name].append((bool(ok), float(fd)))
            rec["planners"][name] = {
                "success": bool(ok), "final_distance": float(fd),
                "chosen_index": j,
                "chosen_disagreement": float(disag[j]),
                "chosen_mean_distance": float(dists[:, j].mean()),
            }
        records.append(rec)

    stats = {k: _planner_stats(v) for k, v in outcomes.items()}

    lam1 = [r["planners"]["ensemble_lambda1"] for r in records]
    succ_dis = [r["chosen_disagreement"] for r in lam1 if r["success"]]
    fail_dis = [r["chosen_disagreement"]
                for r in lam1 if not r["success"]]
    diagnostic = {
        "note": "S21.1 diagnostic, reporting only, no bar. The "
                "chosen candidate's cross-member disagreement "
                "(px) for the lam = 1.0 planner, split by the "
                "episode's outcome; lam = 0's chosen "
                "disagreement alongside for context.",
        "lambda1_chosen_disagreement": {
            "mean_in_successes": float(np.mean(succ_dis)),
            "mean_in_failures": float(np.mean(fail_dis)),
            "mean_overall": float(np.mean(
                [r["chosen_disagreement"] for r in lam1])),
            "n_successes": len(succ_dis), "n_failures": len(fail_dis),
        },
        "lambda0_chosen_disagreement": {
            "mean_in_successes": float(np.mean(
                [r["planners"]["ensemble_lambda0"]
                 ["chosen_disagreement"]
                 for r in records
                 if r["planners"]["ensemble_lambda0"]["success"]])),
            "mean_in_failures": float(np.mean(
                [r["planners"]["ensemble_lambda0"]
                 ["chosen_disagreement"]
                 for r in records
                 if not r["planners"]["ensemble_lambda0"]
                 ["success"]])),
        },
    }

    free_idx = [i for i, r in enumerate(records) if r["noop_success"]]
    free = {"n_free_episodes": len(free_idx), "planners": {}}
    for name in names:
        succ_free = sum(
            int(records[i]["planners"][name]["success"])
            for i in free_idx)
        free["planners"][name] = {
            "successes_on_free": int(succ_free),
            "spoiled": int(len(free_idx) - succ_free),
        }
    return {"planners": stats, "diagnostic": diagnostic,
            "free_episodes": free, "records": records}


def main() -> dict:
    t0 = time.time()
    member0_hash_before = checkpoint_sha256(MEMBER0_CHECKPOINT)

    committee = load_committee()
    member_probes, probe_infos = fit_member_probes(committee)
    member_r2 = [probe_r2(m, p, VAL_BASE)
                 for m, p in zip(committee, member_probes)]

    v8 = load_model("conditioned")
    steady = load_model("steady")
    v10 = load_v10()
    v11 = load_v11()
    # member 0 and v10 are the same checkpoint loaded twice;
    # the reproduction pass uses the load_v10 instance, the
    # committee pass uses the committee instance -- identical
    # weights, identical probe protocol.
    repro_models = {"conditioned": v8, "steady": steady,
                    "v10": v10, "v11": v11}
    repro_probes = {}
    for name, m in repro_models.items():
        if name == "v10":
            repro_probes[name] = member_probes[0]
        else:
            repro_probes[name], _ = fit_position_probe(m)

    s17 = json.loads((ROOT / "results" / "v8_results.json").read_text())
    s18 = json.loads((ROOT / "results" / "v9_results.json").read_text())
    s19 = json.loads(
        (ROOT / "results" / "v10_results.json").read_text())
    s20 = json.loads(
        (ROOT / "results" / "v11_results.json").read_text())

    plan = planning_exam(repro_models, repro_probes)
    pl = plan["planners"]
    drift = {name: drift_under_true_actions(m)
             for name, m in repro_models.items()}
    episodes = generate_episodes()
    mpc = mpc_exam({"steady": steady, "v10": v10, "v11": v11},
                   {"steady": repro_probes["steady"],
                    "v10": repro_probes["v10"],
                    "v11": repro_probes["v11"]},
                   episodes)

    s17_pl = s17["planning_exam"]["planners"]
    s17_drift = s17["drift_under_true_actions"]
    s19_drift = s19["drift_under_true_actions"]["curveA_K8_S17_protocol"]
    s20_drift = s20["drift_under_true_actions"]["curveA_K8_S17_protocol"]
    reproduction = {
        "planning_vs_published": {
            name: {"this_run": pl[name]["successes"],
                   "published": pub}
            for name, pub in (
                ("random", s17_pl["random"]["successes"]),
                ("noop", s17_pl["noop"]["successes"]),
                ("oracle", s17_pl["oracle"]["successes"]),
                ("conditioned", s17_pl["conditioned"]["successes"]),
                ("steady", s17_pl["steady"]["successes"]),
                ("v10", s19["planning_exam_primary"]["planners"]
                 ["v10"]["successes"]),
                ("v11", s20["planning_exam_primary"]["planners"]
                 ["v11"]["successes"]))},
        "drift_curveA_h8_vs_published": {
            name: {"this_run": drift[name]["h8_mse"], "published": pub}
            for name, pub in (
                ("conditioned", s17_drift["conditioned"]["h8_mse"]),
                ("steady", s17_drift["steady"]["h8_mse"]),
                ("v10", s19_drift["v10"]["h8_mse"]),
                ("v11", s20_drift["v11"]["h8_mse"]))},
        "mpc_vs_published": {
            name: {"this_run": mpc[name]["successes"], "published": pub}
            for name, pub in (
                ("steady", s18["mpc_secondary"]["steady"]
                 ["successes"]),
                ("v10", s19["mpc_secondary"]["v10"]["successes"]),
                ("v11", s20["mpc_secondary"]["v11"]["successes"]))},
    }
    repro_ok = (
        all(v["this_run"] == v["published"]
            for v in reproduction["planning_vs_published"].values())
        and all(abs(v["this_run"] - v["published"]) < 1e-9
                for v in
                reproduction["drift_curveA_h8_vs_published"].values())
        and all(v["this_run"] == v["published"]
                for v in reproduction["mpc_vs_published"].values()))
    reproduction["all_match"] = bool(repro_ok)

    exam = committee_exam(committee, member_probes, episodes)
    ex = exam["planners"]
    assert ex["member0"]["successes"] == pl["v10"]["successes"], (
        "committee pass disagrees with the reproduction pass on "
        f"member 0 / v10 solo: {ex['member0']['successes']} vs "
        f"{pl['v10']['successes']}")
    assert exam["free_episodes"]["n_free_episodes"] == \
        pl["noop"]["successes"], (
            "free-episode count disagrees with the reproduction "
            "pass's no-op count")

    ens = ex["ensemble_lambda1"]["successes"]
    bars = {
        "planning": {
            "rule": "ensemble (lam = 1.0) open-loop successes "
                    ">= 2x random baseline "
                    f"(>= {BAR_PLAN_MIN_SUCCESSES_RANDOM}/128 given "
                    "random = 10/128) AND >= 50% of oracle "
                    f"(>= {BAR_PLAN_MIN_SUCCESSES_ORACLE}/128 given "
                    "oracle = 128/128) (S21.1 = S17 bar (ii))",
            "ensemble_successes": int(ens),
            "ensemble_rate": ex["ensemble_lambda1"]["success_rate"],
            "random_successes": pl["random"]["successes"],
            "oracle_successes": pl["oracle"]["successes"],
            "pass_random": bool(
                ens >= BAR_PLAN_MIN_SUCCESSES_RANDOM
                and ex["ensemble_lambda1"]["success_rate"]
                >= 2.0 * pl["random"]["success_rate"]),
            "pass_oracle": bool(
                ens >= BAR_PLAN_MIN_SUCCESSES_ORACLE
                and ex["ensemble_lambda1"]["success_rate"]
                >= 0.5 * pl["oracle"]["success_rate"]),
        },
    }
    bars["planning"]["pass"] = (bars["planning"]["pass_random"]
                                and bars["planning"]["pass_oracle"])

    member_logs = {}
    member_logs["member0"] = json.loads(
        (ROOT / "artifacts" / "v10" / "train_log.json").read_text())
    for k in (1, 2):
        member_logs[f"member{k}"] = json.loads(
            (ROOT / "artifacts" / "v12" / f"member{k}"
             / "train_log.json").read_text())
    member0_hash_after = checkpoint_sha256(MEMBER0_CHECKPOINT)

    results = {
        "section": "S21 v12: the committee -- distrust shaky futures",
        "config": {
            "committee_size": len(committee),
            "member_seeds": [0, 1, 2],
            "member0": "the v10 checkpoint, reused unmodified",
            "member0_checkpoint": str(MEMBER0_CHECKPOINT),
            "member0_sha256_before": member0_hash_before,
            "member0_sha256_after": member0_hash_after,
            "member0_sha256_matches_S21_1":
                bool(member0_hash_before == MEMBER0_SHA256_S21_1
                     and member0_hash_after == MEMBER0_SHA256_S21_1),
            "recipe": "v10 exactly (S19.1): ActionJEPA emb_dim "
                      "128, one-step + rollout (K=4, w=0.3) + "
                      "variance hinge, grad clip 1.0, Adam 2e-3, "
                      "batch 64, 2048 clips base 31000, 30 epochs "
                      "/ 960 steps; members 1-2 differ only in "
                      "RNG seed",
            "penalty_lambda": PENALTY_LAMBDA,
            "combination": "position space only: per-member "
                           "decoded final positions; score = "
                           "mean distance + lambda * sqrt(var_x "
                           "+ var_y) across members",
            "horizon": HORIZON, "n_candidates": N_CANDIDATES,
            "n_episodes": N_EPISODES,
            "bases": {"train": 31000, "val": VAL_BASE,
                      "test": 33000, "plan": 34000},
            "member_train_wall_seconds": {
                k: v["train_wall_seconds"]
                for k, v in member_logs.items()},
            "member_final_pred_loss": {
                k: v["final_pred_loss"]
                for k, v in member_logs.items()},
            "probe_fit": {"members": probe_infos},
            "probe_r2_on_validation": {
                f"member{k}": member_r2[k] for k in range(3)},
        },
        "harness_reproduction": reproduction,
        "member_solo": {f"member{k}": ex[f"member{k}"]
                        for k in range(3)},
        "ensemble": {
            "lambda1_preregistered": ex["ensemble_lambda1"],
            "lambda0_control": ex["ensemble_lambda0"],
        },
        "diagnostic": exam["diagnostic"],
        "free_episodes": exam["free_episodes"],
        "committee_records": exam["records"],
        "bars": bars,
        "eval_wall_seconds": time.time() - t0,
    }
    out_path = ROOT / "results" / "v12_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps({
        "reproduction_all_match": repro_ok,
        "member0_checkpoint_intact":
            results["config"]["member0_sha256_matches_S21_1"],
        "member_solo": {k: v["successes"]
                        for k, v in results["member_solo"].items()},
        "ensemble_lambda1": ex["ensemble_lambda1"]["successes"],
        "ensemble_lambda0_control":
            ex["ensemble_lambda0"]["successes"],
        "diagnostic": exam["diagnostic"],
        "free_episodes": exam["free_episodes"],
        "bars": bars}, indent=2))
    print(f"wrote {out_path}  eval wall "
          f"{results['eval_wall_seconds']:.1f}s")
    return results


if __name__ == "__main__":
    main()
