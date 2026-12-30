"""v13 evaluation (S22): the data-diverse committee, examined.

Order of operations (S22.1): the harness first reproduces the
published record through the shared code -- S17's baselines
and models, S18's MPC, S19's v10, S20's v11 AND S21's
committee (lam = 1.0 at 49/128, lam = 0 at 48/128, solos
39/32/29, the diagnostic means, the free-episode spoil
count, and the win/loss decomposition recomputed from the
committed v12 records) -- and only then is any v13 number
believed.

Exams:
  (a) REPRODUCTION: src.evaluate_v8.planning_exam over
      {v8, v8-steady, v10, v11}, drift under true actions
      (curve A) for the same four, closed-loop MPC for
      {v8-steady, v10, v11}, and src.evaluate_v12's
      committee_exam over the S21 committee -- all compared
      against results/v8_results.json, results/v9_results.json,
      results/v10_results.json, results/v11_results.json and
      results/v12_results.json.
  (b) COMMITTEE EXAM (primary): the same 128 episodes from
      src.evaluate_v9.generate_episodes. Per episode, every
      v13 member's decoded final positions for all 256
      shared candidates are computed ONCE; from that single
      position stack come each member's solo choice, the
      committee-mean choice (lam = 0, the S22.1 control) and
      the pre-registered committee choice
      (lam = PENALTY_LAMBDA = 1.0, carried over from S21.1).
      Member 0's solo count from this pass must equal the
      reproduction pass's v10 count (39/128).
  (c) HYPOTHESIS TEST (reporting, reading pre-registered in
      S22.1): gap = mean chosen disagreement in failures
      minus in successes for the lam = 1.0 planner; a gap
      >= 0.5 px reads "disagreement is now informative",
      below reads "still not informative". Plus the
      penalty's win/loss split (episodes where lam = 1.0
      changes lam = 0's choice: wins vs losses; S21's split
      was 39 changed, 9 won, 8 lost) and the free-episode
      count (of the 8 no-op-solved episodes, how many each
      planner spoils; v12 lam = 1.0 spoiled 6, v10 spoiled 5).

Bar (S22.1 = S17 bar (ii), unmoved): the v13 ensemble
(lam = 1.0) open-loop success is >= 2x the random baseline
AND >= 50% of the oracle. Writes results/v13_results.json.
Checkpoints are read from artifacts/v13/, artifacts/v12/,
artifacts/v10/, artifacts/v11/ and artifacts/v8/; nothing
prior is modified (member 0's checkpoint sha256 is recorded
before and after the run and must not change).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import ensemble as ens12
from . import ensemble_v13 as ens13
from .evaluate_v10 import load_v10
from .evaluate_v11 import load_v11
from .evaluate_v12 import committee_exam
from .evaluate_v8 import (drift_under_true_actions, load_model,
                          planning_exam)
from .evaluate_v9 import generate_episodes, mpc_exam
from .interactive import VAL_BASE
from .planner import (HORIZON, N_CANDIDATES, fit_position_probe,
                      probe_r2)

ROOT = Path(__file__).resolve().parent.parent
N_EPISODES = 128
MEMBER0_SHA256_S22_1 = (
    "e003b46c55dc9ff3c6904ecfd2870de66ec42e1e4a9929c420a66cc68903860d")
BAR_PLAN_MIN_SUCCESSES_RANDOM = 20    # >= 2x the 10/128 baseline
BAR_PLAN_MIN_SUCCESSES_ORACLE = 64    # >= 50% of the 128/128 oracle
HYPOTHESIS_GAP_THRESHOLD_PX = 0.5     # S22.1 pre-registered reading
V12_PUBLISHED_WIN_LOSS = {"n_changed": 39, "penalty_wins": 9,
                          "penalty_losses": 8}   # S21.3


def win_loss_split(records: list[dict]) -> dict:
    """The disagreement penalty's win/loss split: on episodes
    where the lam = 1.0 planner chooses a different candidate
    than the lam = 0 planner, how many changes are wins
    (lam = 1.0 succeeds, lam = 0 fails) vs losses (reverse).
    The rest changed the choice but not the outcome."""
    changed = wins = losses = 0
    for r in records:
        l0 = r["planners"]["ensemble_lambda0"]
        l1 = r["planners"]["ensemble_lambda1"]
        if l1["chosen_index"] != l0["chosen_index"]:
            changed += 1
            if l1["success"] and not l0["success"]:
                wins += 1
            elif l0["success"] and not l1["success"]:
                losses += 1
    return {"n_changed": int(changed), "penalty_wins": int(wins),
            "penalty_losses": int(losses),
            "changed_same_outcome": int(changed - wins - losses)}


def main() -> dict:
    t0 = time.time()
    member0_hash_before = ens13.checkpoint_sha256(
        ens13.MEMBER0_CHECKPOINT)

    committee = ens13.load_committee()
    member_probes, probe_infos = ens13.fit_member_probes(committee)
    member_r2 = [probe_r2(m, p, VAL_BASE)
                 for m, p in zip(committee, member_probes)]

    v8 = load_model("conditioned")
    steady = load_model("steady")
    v10 = load_v10()
    v11 = load_v11()
    # member 0 and v10 are the same checkpoint loaded twice;
    # member 0's probe is fitted on base 31000 (its own
    # stream), which is exactly the probe the reproduction
    # pass uses for v10 -- as in S21.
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
    s21 = json.loads(
        (ROOT / "results" / "v12_results.json").read_text())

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

    # S21's committee, re-run through the shared committee
    # exam (its own members, its own probes on base 31000).
    committee12 = ens12.load_committee()
    probes12, _ = ens12.fit_member_probes(committee12)
    exam12 = committee_exam(committee12, probes12, episodes)
    ex12 = exam12["planners"]
    diag12 = exam12["diagnostic"]["lambda1_chosen_disagreement"]
    s21_diag = s21["diagnostic"]["lambda1_chosen_disagreement"]
    v12_win_loss_recomputed = win_loss_split(s21["committee_records"])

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
        "v12_committee_vs_published": {
            "member0": {"this_run": ex12["member0"]["successes"],
                        "published":
                            s21["member_solo"]["member0"]["successes"]},
            "member1": {"this_run": ex12["member1"]["successes"],
                        "published":
                            s21["member_solo"]["member1"]["successes"]},
            "member2": {"this_run": ex12["member2"]["successes"],
                        "published":
                            s21["member_solo"]["member2"]["successes"]},
            "ensemble_lambda0": {
                "this_run": ex12["ensemble_lambda0"]["successes"],
                "published":
                    s21["ensemble"]["lambda0_control"]["successes"]},
            "ensemble_lambda1": {
                "this_run": ex12["ensemble_lambda1"]["successes"],
                "published": s21["ensemble"]["lambda1_preregistered"]
                    ["successes"]},
            "diagnostic_mean_in_successes": {
                "this_run": diag12["mean_in_successes"],
                "published": s21_diag["mean_in_successes"]},
            "diagnostic_mean_in_failures": {
                "this_run": diag12["mean_in_failures"],
                "published": s21_diag["mean_in_failures"]},
            "free_episodes_spoiled_lambda1": {
                "this_run": exam12["free_episodes"]["planners"]
                    ["ensemble_lambda1"]["spoiled"],
                "published": s21["free_episodes"]["planners"]
                    ["ensemble_lambda1"]["spoiled"]},
            "win_loss_from_committed_records": {
                "recomputed": v12_win_loss_recomputed,
                "published_S21_3": V12_PUBLISHED_WIN_LOSS},
        },
    }
    repro_ok = (
        all(v["this_run"] == v["published"]
            for v in reproduction["planning_vs_published"].values())
        and all(abs(v["this_run"] - v["published"]) < 1e-9
                for v in
                reproduction["drift_curveA_h8_vs_published"].values())
        and all(v["this_run"] == v["published"]
                for v in reproduction["mpc_vs_published"].values())
        and all(
            reproduction["v12_committee_vs_published"][k]["this_run"]
            == reproduction["v12_committee_vs_published"][k]
            ["published"]
            for k in ("member0", "member1", "member2",
                      "ensemble_lambda0", "ensemble_lambda1",
                      "free_episodes_spoiled_lambda1"))
        and abs(diag12["mean_in_successes"]
                - s21_diag["mean_in_successes"]) < 0.01
        and abs(diag12["mean_in_failures"]
                - s21_diag["mean_in_failures"]) < 0.01
        and all(v12_win_loss_recomputed[k] == v
                for k, v in V12_PUBLISHED_WIN_LOSS.items()))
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

    diag = exam["diagnostic"]["lambda1_chosen_disagreement"]
    gap = float(diag["mean_in_failures"] - diag["mean_in_successes"])
    hypothesis = {
        "rule": "S22.1: gap = mean chosen disagreement in "
                "failures minus in successes for the lam = 1.0 "
                "planner; gap >= 0.5 px reads 'disagreement is "
                "now informative', below reads 'still not "
                "informative'",
        "gap_px": gap,
        "threshold_px": HYPOTHESIS_GAP_THRESHOLD_PX,
        "mean_in_successes": diag["mean_in_successes"],
        "mean_in_failures": diag["mean_in_failures"],
        "reading": ("informative" if gap >= HYPOTHESIS_GAP_THRESHOLD_PX
                    else "still not informative"),
        "v12_gap_px": float(s21_diag["mean_in_failures"]
                            - s21_diag["mean_in_successes"]),
    }
    win_loss = win_loss_split(exam["records"])

    ens = ex["ensemble_lambda1"]["successes"]
    bars = {
        "planning": {
            "rule": "ensemble (lam = 1.0) open-loop successes "
                    ">= 2x random baseline "
                    f"(>= {BAR_PLAN_MIN_SUCCESSES_RANDOM}/128 given "
                    "random = 10/128) AND >= 50% of oracle "
                    f"(>= {BAR_PLAN_MIN_SUCCESSES_ORACLE}/128 given "
                    "oracle = 128/128) (S22.1 = S17 bar (ii))",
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
            (ROOT / "artifacts" / "v13" / f"member{k}"
             / "train_log.json").read_text())
    member0_hash_after = ens13.checkpoint_sha256(
        ens13.MEMBER0_CHECKPOINT)

    results = {
        "section": "S22 v13: the data-diverse committee -- "
                   "three kitchens",
        "config": {
            "committee_size": len(committee),
            "member_seeds": list(ens13.MEMBER_SEEDS),
            "member_data_bases": {
                f"member{k}": ens13.MEMBER_DATA_BASES[k]
                for k in range(3)},
            "member0": "the v10 checkpoint, reused unmodified",
            "member0_checkpoint": str(ens13.MEMBER0_CHECKPOINT),
            "member0_sha256_before": member0_hash_before,
            "member0_sha256_after": member0_hash_after,
            "member0_sha256_matches_S22_1":
                bool(member0_hash_before == MEMBER0_SHA256_S22_1
                     and member0_hash_after == MEMBER0_SHA256_S22_1),
            "recipe": "v10 exactly (S19.1): ActionJEPA emb_dim "
                      "128, one-step + rollout (K=4, w=0.3) + "
                      "variance hinge, grad clip 1.0, Adam 2e-3, "
                      "batch 64, 2048 clips, 30 epochs / 960 "
                      "steps; members differ ONLY in RNG seed "
                      "and training stream (member 0: base "
                      "31000, member 1: base 35000, member 2: "
                      "base 36000) -- S22.1",
            "penalty_lambda": ens13.PENALTY_LAMBDA,
            "penalty_lambda_source": "imported from src.ensemble "
                                     "(S21.1's constant, carried "
                                     "over, not re-tuned)",
            "combination": "position space only: per-member "
                           "decoded final positions; score = "
                           "mean distance + lambda * sqrt(var_x "
                           "+ var_y) across members",
            "horizon": HORIZON, "n_candidates": N_CANDIDATES,
            "n_episodes": N_EPISODES,
            "bases": {"train_member0": 31000, "train_member1": 35000,
                      "train_member2": 36000, "val": VAL_BASE,
                      "test": 33000, "plan": 34000},
            "member_train_wall_seconds": {
                k: v["train_wall_seconds"]
                for k, v in member_logs.items()},
            "member_final_pred_loss": {
                k: v["final_pred_loss"]
                for k, v in member_logs.items()},
            "member_data_base_from_logs": {
                k: v["data_base"] for k, v in member_logs.items()},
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
        "hypothesis_test": hypothesis,
        "win_loss_split": {
            "v13_lambda1_vs_lambda0": win_loss,
            "v12_lambda1_vs_lambda0": v12_win_loss_recomputed,
        },
        "free_episodes": exam["free_episodes"],
        "vs_v12": {
            "v12_ensemble_lambda1":
                s21["ensemble"]["lambda1_preregistered"]["successes"],
            "v12_ensemble_lambda0":
                s21["ensemble"]["lambda0_control"]["successes"],
            "v12_member_solo": {
                k: s21["member_solo"][k]["successes"]
                for k in ("member0", "member1", "member2")},
            "v12_free_episodes_spoiled_lambda1":
                s21["free_episodes"]["planners"]
                ["ensemble_lambda1"]["spoiled"],
            "v12_gap_px": hypothesis["v12_gap_px"],
        },
        "committee_records": exam["records"],
        "bars": bars,
        "eval_wall_seconds": time.time() - t0,
    }
    out_path = ROOT / "results" / "v13_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps({
        "reproduction_all_match": repro_ok,
        "member0_checkpoint_intact":
            results["config"]["member0_sha256_matches_S22_1"],
        "member_solo": {k: v["successes"]
                        for k, v in results["member_solo"].items()},
        "ensemble_lambda1": ex["ensemble_lambda1"]["successes"],
        "ensemble_lambda0_control":
            ex["ensemble_lambda0"]["successes"],
        "hypothesis_test": hypothesis,
        "win_loss_split": win_loss,
        "free_episodes": exam["free_episodes"],
        "bars": bars}, indent=2))
    print(f"wrote {out_path}  eval wall "
          f"{results['eval_wall_seconds']:.1f}s")
    return results


if __name__ == "__main__":
    main()
