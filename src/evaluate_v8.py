"""v8 evaluation (S17): the prediction exam and the planning exam.

Prediction exam (held-out interactive test clips, base 33000):
teacher-forced one-step embedding MSE for v8 / v8-steady / the
action-blind control, overall and split by whether the transition's
governing action was a push or a no-op; rollout drift under the
clips' true future actions for the two action-conditioned models.

Planning exam (128 fresh episodes, base 34000): each episode gives
the planners its first two frames and a goal square; H = 10 actions
are chosen by random shooting (N = 256 candidates, the SAME set
for every planner on that episode) and executed in the real
simulator. Planners: v8, v8-steady (learned model + own probe),
random actions, no-op, and the oracle (same shooting through the
true simulator). Success = ball centre inside the 8x8 target
square at the final state.

Writes results/v8_results.json. Checkpoints are read from
artifacts/v8/<variant>/model.pt; nothing prior is modified.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .action_model import (ActionJEPA, action_rollout_predictions,
                           one_step_errors, transition_actions)
from .data import _initial_state, _step, render
from .interactive import (N_ACTIONS, PLAN_BASE, TEST_BASE, VAL_BASE,
                          make_interactive_sequences)
from .planner import (GOAL_HI, GOAL_LO, HORIZON, N_CANDIDATES,
                      execute_and_score, fit_position_probe,
                      plan_learned, plan_oracle, probe_r2)

ROOT = Path(__file__).resolve().parent.parent
N_TEST = 128
N_EPISODES = 128
BAR_OVERALL_MSE = 0.030        # bar (i-b), S17.1
BAR_PLAN_RANDOM_MULT = 2.0     # bar (ii), S17.1
BAR_PLAN_ORACLE_FRAC = 0.5     # bar (ii), S17.1


def load_model(variant: str) -> ActionJEPA:
    ckpt = torch.load(ROOT / "artifacts" / "v8" / variant / "model.pt",
                      weights_only=False)
    model = ActionJEPA(use_action=ckpt["use_action"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def prediction_exam(models: dict) -> dict:
    frames_np, _, actions_np = make_interactive_sequences(
        N_TEST, seed=TEST_BASE)
    frames = torch.from_numpy(frames_np)
    actions = torch.from_numpy(actions_np)
    ta = transition_actions(actions, 2).numpy()      # (B, T-2)
    push = ta != 0
    out = {"n_clips": N_TEST, "n_transitions": int(ta.size),
           "n_push_transitions": int(push.sum()),
           "n_noop_transitions": int((~push).sum()), "models": {}}
    for name, model in models.items():
        err = one_step_errors(model, frames, actions).numpy()
        out["models"][name] = {
            "overall_mse": float(err.mean()),
            "push_mse": float(err[push].mean()),
            "noop_mse": float(err[~push].mean()),
        }
    return out


def drift_under_true_actions(model: ActionJEPA) -> dict:
    """Rollout error per horizon when the rollout is conditioned on
    the clips' TRUE future actions (test base 33000)."""
    frames_np, _, actions_np = make_interactive_sequences(
        N_TEST, seed=TEST_BASE)
    frames = torch.from_numpy(frames_np)
    actions = torch.from_numpy(actions_np)
    z = model.encode_sequence(frames)
    with torch.no_grad():
        preds = action_rollout_predictions(model, z, actions, 8)
    starts = list(range(model.context - 1, z.shape[1] - 8))
    target = z.numpy()
    errs = []
    for h in range(8):
        tgt = np.stack([target[:, i + h + 1] for i in starts], axis=1)
        errs.append(float(((preds[:, :, h].numpy() - tgt) ** 2)
                          .mean(axis=-1).mean()))
    return {"horizons": list(range(1, 9)), "mse_by_horizon": errs,
            "h8_mse": errs[-1]}


def planning_exam(models: dict, probes: dict) -> dict:
    rng = np.random.default_rng(PLAN_BASE)
    names = list(models) + ["random", "noop", "oracle"]
    succ = {k: 0 for k in names}
    final_dist = {k: [] for k in names}
    fail_dist = {k: [] for k in names}
    for ep in range(N_EPISODES):
        state0 = _initial_state(rng)
        state1 = _step(state0, bounce=True)   # plain physics step
        goal = rng.uniform(GOAL_LO, GOAL_HI, size=2)
        candidates = rng.integers(0, N_ACTIONS,
                                  size=(N_CANDIDATES, HORIZON))
        random_seq = rng.integers(0, N_ACTIONS, size=HORIZON)
        frames2 = render(np.stack([state0, state1]))
        chosen = {}
        for name, model in models.items():
            chosen[name] = plan_learned(model, probes[name], frames2,
                                        goal, candidates)
        chosen["random"] = random_seq
        chosen["noop"] = np.zeros(HORIZON, dtype=np.int64)
        chosen["oracle"] = plan_oracle(state1, goal, candidates)
        for name, seq in chosen.items():
            ok, dist = execute_and_score(state1, seq, goal)
            succ[name] += int(ok)
            final_dist[name].append(dist)
            if not ok:
                fail_dist[name].append(dist)
    out = {"n_episodes": N_EPISODES, "horizon": HORIZON,
           "n_candidates": N_CANDIDATES, "planners": {}}
    for name in names:
        fd = np.array(final_dist[name])
        ffd = np.array(fail_dist[name])
        out["planners"][name] = {
            "successes": int(succ[name]),
            "success_rate": succ[name] / N_EPISODES,
            "mean_final_distance": float(fd.mean()),
            "median_final_distance": float(np.median(fd)),
            "failure_mean_final_distance":
                float(ffd.mean()) if len(ffd) else None,
            "failure_median_final_distance":
                float(np.median(ffd)) if len(ffd) else None,
            "n_failures": int(len(ffd)),
        }
    return out


def main() -> dict:
    t0 = time.time()
    variants = ("conditioned", "steady", "blind")
    models = {v: load_model(v) for v in variants}
    train_logs = {}
    for v in variants:
        p = ROOT / "artifacts" / "v8" / v / "train_log.json"
        train_logs[v] = json.loads(p.read_text())

    pred = prediction_exam(models)
    drift = {v: drift_under_true_actions(models[v])
             for v in ("conditioned", "steady")}

    probes, probe_info, probe_scores = {}, {}, {}
    for v in ("conditioned", "steady"):
        probes[v], probe_info[v] = fit_position_probe(models[v])
        probe_scores[v] = probe_r2(models[v], probes[v], VAL_BASE)

    plan = planning_exam(
        {"conditioned": models["conditioned"],
         "steady": models["steady"]}, probes)

    v8, blind = pred["models"]["conditioned"], pred["models"]["blind"]
    pl = plan["planners"]
    bars = {
        "i_a_action_matters": {
            "rule": "v8 push-transition MSE < blind push-transition "
                    "MSE (test base 33000)",
            "v8_push_mse": v8["push_mse"],
            "blind_push_mse": blind["push_mse"],
            "pass": bool(v8["push_mse"] < blind["push_mse"]),
        },
        "i_b_absolute_anchor": {
            "rule": f"v8 overall one-step MSE <= {BAR_OVERALL_MSE} "
                    "(1.5x v2's ~0.02)",
            "v8_overall_mse": v8["overall_mse"],
            "pass": bool(v8["overall_mse"] <= BAR_OVERALL_MSE),
        },
        "ii_planning": {
            "rule": "v8 success >= 2x random AND >= 50% of oracle "
                    "(128 episodes)",
            "v8_rate": pl["conditioned"]["success_rate"],
            "random_rate": pl["random"]["success_rate"],
            "oracle_rate": pl["oracle"]["success_rate"],
            "pass_random": bool(pl["conditioned"]["success_rate"]
                                >= BAR_PLAN_RANDOM_MULT
                                * pl["random"]["success_rate"]),
            "pass_oracle": bool(pl["conditioned"]["success_rate"]
                                >= BAR_PLAN_ORACLE_FRAC
                                * pl["oracle"]["success_rate"]),
        },
        "ii_planning_steady_secondary": {
            "rule": "v8-steady vs the same two numbers (secondary "
                    "reading, S17.1)",
            "steady_rate": pl["steady"]["success_rate"],
            "pass_random": bool(pl["steady"]["success_rate"]
                                >= BAR_PLAN_RANDOM_MULT
                                * pl["random"]["success_rate"]),
            "pass_oracle": bool(pl["steady"]["success_rate"]
                                >= BAR_PLAN_ORACLE_FRAC
                                * pl["oracle"]["success_rate"]),
        },
    }
    bars["ii_planning"]["pass"] = (bars["ii_planning"]["pass_random"]
                                   and bars["ii_planning"]["pass_oracle"])
    bars["ii_planning_steady_secondary"]["pass"] = (
        bars["ii_planning_steady_secondary"]["pass_random"]
        and bars["ii_planning_steady_secondary"]["pass_oracle"])

    results = {
        "section": "S17 v8: action-conditioned JEPA + planning",
        "config": {
            "impulse": 1.5, "horizon": HORIZON,
            "n_candidates": N_CANDIDATES, "n_episodes": N_EPISODES,
            "bases": {"train": 31000, "val": VAL_BASE,
                      "test": TEST_BASE, "plan": PLAN_BASE},
            "variants": {v: {"params": train_logs[v]["params"],
                             "train_wall_seconds":
                                 train_logs[v]["train_wall_seconds"],
                             "final_pred_loss":
                                 train_logs[v]["final_pred_loss"]}
                         for v in variants},
        },
        "prediction_exam": pred,
        "drift_under_true_actions": drift,
        "probe_r2_on_validation": probe_scores,
        "probe_fit": probe_info,
        "planning_exam": plan,
        "bars": bars,
        "eval_wall_seconds": time.time() - t0,
    }
    out_path = ROOT / "results" / "v8_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps({"prediction": pred["models"], "bars": bars,
                      "planning": {k: v["success_rate"]
                                   for k, v in pl.items()}},
                     indent=2))
    print(f"wrote {out_path}  eval wall {results['eval_wall_seconds']:.1f}s")
    return results


if __name__ == "__main__":
    main()
