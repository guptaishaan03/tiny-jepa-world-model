"""S15 tidy-up: second seeds + a bigger test set.

A robustness study of the three contenders that already exist -- v2
(S8), arm C (S12) and v6 split-note (S13). No new architectures, no
hyperparameter changes, no bar-moving: this module only MEASURES
the published models harder, because every headline so far rests on
one training seed and 32 test clips per type, and two of the most
interesting results (arm C growth x21.4 vs a x20 bar; v6 reversal
0.81 vs a 0.85 bar, growth x23.0 vs x20) are near-misses inside
that noise.

PRE-REGISTRATION (written before any run below; the same text is
REPORT.md S15.1):

  * Second seed: each contender retrained with training seed 1 and
    data bases shifted by exactly +10000 (train 11000, val 12000,
    test 13000). Identical recipes otherwise.
  * Big test: 512 possible + 512 impossible (128 per type), base
    23000, disjoint from every prior split; enlarged validation
    256 + 256, base 22000, used ONLY for detection thresholds on
    the big test. All six checkpoints (3 models x 2 seeds) are
    evaluated on it.
  * Sanity: the seed-0 checkpoints are re-evaluated on the ORIGINAL
    splits (val 2000 / test 3000) through this module's code path
    and checked against their published numbers.
  * Metrics: the S8/S9/S13 protocols unchanged -- one-step AUC
    mean/max, per-type detection (reversal headline), overall
    detection, false alarms; rollout drift h=1/2/4/8 + growth and
    fixed-target detection AUC by horizon; v6 as sharp / steady /
    combined.
  * Reading rule: a near-miss HOLDS if the quantity lands on the
    same side of its old bar in both seeds on the big test; it
    FLIPS if it lands on the other side in either. Headlines for
    these three models are reported as two-seed means with ranges.
    The S12/S13 verdicts are NOT re-judged on this data; this study
    reports where the same quantities measure now and what that
    implies about noise vs reality.

Usage:  python -m src.tidyup [--skip-train]
Writes: results/tidyup_results.json; seed-1 checkpoints and train
        logs under artifacts/tidyup/<model>_seed1/. All v1-v6
        results and checkpoints are read, never written.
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
from .evaluate_rollout import HORIZONS
from .evaluate_v4 import load_model as load_jepa, rollout_block
from .evaluate_v6 import load_split_model, onestep_block
from .model import count_parameters
from .train import train

ROOT = Path(__file__).resolve().parent.parent

# Generation seed bases. Prior splits used 1000 (train) / 2000 (val)
# / 3000 (test); seed-1 splits are those +10000; the big splits use
# fresh bases above all of them. build_split derives per-type bases
# as base+100+i, so bases must stay >200 apart to be disjoint.
BASES = {
    "original": {"val": 2000, "test": 3000},
    "seed1": {"train": 11000, "val": 12000, "test": 13000},
    "big": {"val": 22000, "test": 23000},
}
SEED1_TRAIN_BASE = BASES["seed1"]["train"]

MODELS = [
    {"name": "v2", "kind": "jepa",
     "seed0_checkpoint": "artifacts/v2/model.pt",
     "train_kwargs": {"context": 2}},
    {"name": "armC", "kind": "jepa",
     "seed0_checkpoint": "artifacts/v5/C/model.pt",
     "train_kwargs": {"context": 2, "rollout_steps": 4,
                      "rollout_weight": 0.3}},
    {"name": "v6", "kind": "split",
     "seed0_checkpoint": "artifacts/v6/model.pt",
     "train_kwargs": {"context": 2, "rollout_steps": 4,
                      "rollout_weight": 0.3, "split": True}},
]

PREREGISTRATION = {
    "models": ["v2 (context=2, one-step only)",
               "armC (context=2, rollout K=4 weight 0.3, clipping)",
               "v6 (split-note 32/32; sharp one-step only; steady "
               "arm-C dose; gradient isolation as built)"],
    "second_seed": "training seed 1; data bases shifted +10000 "
                   "(train 11000, val 12000, test 13000); recipes "
                   "identical to the seed-0 runs",
    "big_test": "512 possible + 512 impossible (128 per type), "
                "generation base 23000; enlarged validation 256 + "
                "256, base 22000, used only for detection "
                "thresholds on the big test; disjoint from all "
                "prior splits (1000-3000, 11000-13000)",
    "evaluations": ["seed-0 checkpoints on the original splits "
                    "(sanity vs published numbers)",
                    "seed-1 checkpoints on their own splits "
                    "(val 12000 / test 13000, 128 + 128)",
                    "all six checkpoints on the big test"],
    "metrics": "S8 one-step protocol (AUC mean/max, per-type "
               "detection, overall detection, false alarms) and "
               "S9 rollout protocols (shared-start drift h=1/2/4/8 "
               "+ growth h8/h1, fixed-target detection AUC by "
               "horizon); v6 reported as sharp / steady / combined "
               "per S13",
    "reading_rule": "a near-miss holds if the quantity lands on "
                    "the same side of its old bar in BOTH seeds on "
                    "the big test; it flips if it lands on the "
                    "other side in either. Headlines are two-seed "
                    "means with ranges. The S12/S13 pre-registered "
                    "verdicts are not re-judged on this data.",
    "bars_reported_not_rejudged": {
        "armC_drift_growth_max": 20.0,
        "v6_sharp_reversal_min": 0.85,
        "v6_sharp_mean_auc_min": 0.975,
        "v6_steady_drift_h8_max": 0.65,
        "v6_steady_growth_max": 20.0,
    },
    "fixed": "no new architectures, no hyperparameter changes, no "
             "threshold tuning on any test split (thresholds from "
             "the matching validation split only)",
}


# ------------------------------------------------------------------
# Small pure helpers (unit-tested in tests/test_tidyup.py).

def side_of(value: float, bar: float, direction: str) -> str:
    """Which side of a bar a value is on: 'pass' or 'fail'.
    direction 'min': pass means value >= bar; 'max': value <= bar."""
    if direction == "min":
        return "pass" if value >= bar else "fail"
    if direction == "max":
        return "pass" if value <= bar else "fail"
    raise ValueError(f"unknown direction {direction!r}")


def same_side(values: list, bar: float, direction: str) -> bool:
    """True iff every value is on the SAME side of the bar (the
    pre-registered 'holds' criterion; pass or fail both count as
    holding, as long as both seeds agree)."""
    sides = {side_of(v, bar, direction) for v in values}
    return len(sides) == 1


def drift_map(roll_block: list) -> dict:
    return {e["horizon"]: e["drift_shared_starts"]
            ["rollout_mean_error_possible"] for e in roll_block}


def growth_of(drift: dict) -> float:
    return drift[8] / drift[1]


def det_auc_map(roll_block: list) -> dict:
    return {e["horizon"]: e["detection_fixed_targets"]["auc"]
            for e in roll_block}


# ------------------------------------------------------------------
# Evaluation blocks (identical protocols to S8/S9/S13).

def eval_jepa(model, val, test) -> dict:
    val_frames, val_labels, _ = val
    test_frames, test_labels, test_types = test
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
    roll = rollout_block(model, val_frames, val_labels, test_frames,
                         test_labels, test_types)
    return {"onestep": onestep, "rollout": roll}


def eval_split(model, val, test) -> dict:
    val_frames, val_labels, _ = val
    test_frames, test_labels, test_types = test
    return {
        "sharp_onestep": onestep_block(model.half_view("sharp"),
                                       val_frames, val_labels,
                                       test_frames, test_labels,
                                       test_types),
        "steady_rollout": rollout_block(model.half_view("steady"),
                                        val_frames, val_labels,
                                        test_frames, test_labels,
                                        test_types),
        "combined_onestep": onestep_block(model, val_frames, val_labels,
                                          test_frames, test_labels,
                                          test_types),
        "combined_rollout": rollout_block(model, val_frames, val_labels,
                                          test_frames, test_labels,
                                          test_types),
    }


def headline_jepa(ev: dict) -> dict:
    mean_row, max_row = ev["onestep"]
    drift = drift_map(ev["rollout"])
    return {
        "auc_mean": mean_row["auc"], "auc_max": max_row["auc"],
        "reversal": mean_row["per_type"]["reversal"]["detection_rate"],
        "reversal_max_scorer": max_row["per_type"]["reversal"]
        ["detection_rate"],
        "overall_detection": mean_row["overall_impossible_detection_rate"],
        "false_alarm": mean_row["false_alarm_rate_on_possible"],
        "drift": {str(h): drift[h] for h in HORIZONS},
        "drift_growth": growth_of(drift),
        "detection_auc_by_horizon": {str(h): v for h, v in
                                     det_auc_map(ev["rollout"]).items()},
    }


def headline_split(ev: dict) -> dict:
    sharp = ev["sharp_onestep"][0]
    s_drift = drift_map(ev["steady_rollout"])
    comb = ev["combined_onestep"][0]
    c_drift = drift_map(ev["combined_rollout"])
    return {
        "sharp": {
            "auc_mean": sharp["auc"],
            "auc_max": ev["sharp_onestep"][1]["auc"],
            "reversal": sharp["per_type"]["reversal"]["detection_rate"],
            "overall_detection":
                sharp["overall_impossible_detection_rate"],
            "false_alarm": sharp["false_alarm_rate_on_possible"],
        },
        "steady": {
            "drift": {str(h): s_drift[h] for h in HORIZONS},
            "drift_growth": growth_of(s_drift),
            "detection_auc_by_horizon":
                {str(h): v for h, v in
                 det_auc_map(ev["steady_rollout"]).items()},
        },
        "combined": {
            "auc_mean": comb["auc"],
            "reversal": comb["per_type"]["reversal"]["detection_rate"],
            "overall_detection":
                comb["overall_impossible_detection_rate"],
            "false_alarm": comb["false_alarm_rate_on_possible"],
            "drift": {str(h): c_drift[h] for h in HORIZONS},
            "drift_growth": growth_of(c_drift),
        },
    }


def headline(kind: str, ev: dict) -> dict:
    return headline_jepa(ev) if kind == "jepa" else headline_split(ev)


# ------------------------------------------------------------------
# Published numbers (sanity reference; read-only).

def published() -> dict:
    v2_one = json.loads((ROOT / "results" / "v2_results.json")
                        .read_text())["models"]
    v3 = json.loads((ROOT / "results" / "v3_results.json").read_text())
    v5 = json.loads((ROOT / "results" / "v5_sweep_results.json")
                    .read_text())
    arm_c = next(a for a in v5["arms"] if a["name"] == "armC")
    v6 = json.loads((ROOT / "results" / "v6_results.json").read_text())

    def jepa_head(one, roll):
        drift = {e["horizon"]: e["drift_shared_starts"]
                 ["rollout_mean_error_possible"] for e in roll}
        return {"auc_mean": one[0]["auc"],
                "reversal": one[0]["per_type"]["reversal"]
                ["detection_rate"],
                "drift_h1": drift[1], "drift_h8": drift[8],
                "drift_growth": drift[8] / drift[1]}

    v6_sharp = v6["sharp_exam_onestep"]
    v6_steady_drift = {e["horizon"]: e["drift_shared_starts"]
                       ["rollout_mean_error_possible"]
                       for e in v6["steady_exam_rollout"]}
    return {
        "v2": jepa_head(v2_one, v3["horizons"]),
        "armC": jepa_head(arm_c["evaluation"]["onestep"],
                          arm_c["evaluation"]["rollout"]),
        "v6": {
            "sharp_auc_mean": v6_sharp[0]["auc"],
            "sharp_reversal": v6_sharp[0]["per_type"]["reversal"]
            ["detection_rate"],
            "steady_drift_h1": v6_steady_drift[1],
            "steady_drift_h8": v6_steady_drift[8],
            "steady_growth": v6_steady_drift[8] / v6_steady_drift[1],
            "combined_reversal": v6["combined_onestep"][0]
            ["per_type"]["reversal"]["detection_rate"],
        },
    }


def sanity_diffs(name: str, head: dict, pub: dict) -> dict:
    """Max |diff| between this study's seed-0/original-split headline
    and the published headline, per quantity group."""
    if name in ("v2", "armC"):
        pairs = [("auc_mean", head["auc_mean"], pub["auc_mean"]),
                 ("reversal", head["reversal"], pub["reversal"]),
                 ("drift_h1", head["drift"]["1"], pub["drift_h1"]),
                 ("drift_h8", head["drift"]["8"], pub["drift_h8"])]
    else:
        pairs = [("sharp_auc_mean", head["sharp"]["auc_mean"],
                  pub["sharp_auc_mean"]),
                 ("sharp_reversal", head["sharp"]["reversal"],
                  pub["sharp_reversal"]),
                 ("steady_drift_h1", head["steady"]["drift"]["1"],
                  pub["steady_drift_h1"]),
                 ("steady_drift_h8", head["steady"]["drift"]["8"],
                  pub["steady_drift_h8"]),
                 ("combined_reversal", head["combined"]["reversal"],
                  pub["combined_reversal"])]
    return {k: abs(a - b) for k, a, b in pairs}


# ------------------------------------------------------------------

def load_any(kind: str, path: Path):
    return load_jepa(path) if kind == "jepa" else load_split_model(path)


def two_seed_summary(pairs: dict) -> dict:
    """pairs: {quantity: (seed0_value, seed1_value)} -> mean + range."""
    out = {}
    for k, (a, b) in pairs.items():
        out[k] = {"seed0": a, "seed1": b, "mean": (a + b) / 2,
                  "range": [min(a, b), max(a, b)]}
    return out


def main(skip_train: bool = False):
    torch.set_num_threads(4)
    t_start = time.time()

    splits = {
        "original": (build_split(64, 16, seed_base=BASES["original"]["val"]),
                     build_split(128, 32,
                                 seed_base=BASES["original"]["test"])),
        "seed1": (build_split(64, 16, seed_base=BASES["seed1"]["val"]),
                  build_split(128, 32, seed_base=BASES["seed1"]["test"])),
        "big": (build_split(256, 64, seed_base=BASES["big"]["val"]),
                build_split(512, 128, seed_base=BASES["big"]["test"])),
    }

    pub = published()
    runs = {}
    sanity = {}
    train_seconds = {}

    # 1. Sanity: seed-0 checkpoints on the original splits.
    seed0_models = {}
    for spec in MODELS:
        model = load_any(spec["kind"], ROOT / spec["seed0_checkpoint"])
        seed0_models[spec["name"]] = model
        ev = (eval_jepa(model, *splits["original"]) if spec["kind"] == "jepa"
              else eval_split(model, *splits["original"]))
        head = headline(spec["kind"], ev)
        runs[f"{spec['name']}_seed0_original"] = {
            "model": spec["name"], "seed": 0, "eval_split": "original",
            "evaluation": ev, "headline": head}
        sanity[spec["name"]] = sanity_diffs(spec["name"], head,
                                            pub[spec["name"]])
        print(f"sanity {spec['name']}: max |diff| vs published = "
              f"{max(sanity[spec['name']].values()):.2e}", flush=True)

    # 2. Train seed 1 (identical recipes, seed 1, data base 11000).
    seed1_models = {}
    for spec in MODELS:
        out_dir = ROOT / "artifacts" / "tidyup" / f"{spec['name']}_seed1"
        if not skip_train:
            log = train(epochs=30, n_train=512, seed=1,
                        data_base=SEED1_TRAIN_BASE,
                        out_dir=out_dir, **spec["train_kwargs"])
        else:
            log = json.loads((out_dir / "train_log.json").read_text())
        train_seconds[spec["name"]] = log["train_wall_seconds"]
        seed1_models[spec["name"]] = load_any(spec["kind"],
                                              out_dir / "model.pt")
        print(f"trained {spec['name']} seed 1 in "
              f"{log['train_wall_seconds']:.1f}s", flush=True)

    # 3a. Seed-1 checkpoints on their own splits.
    for spec in MODELS:
        ev = (eval_jepa(seed1_models[spec["name"]], *splits["seed1"])
              if spec["kind"] == "jepa"
              else eval_split(seed1_models[spec["name"]], *splits["seed1"]))
        runs[f"{spec['name']}_seed1_own"] = {
            "model": spec["name"], "seed": 1, "eval_split": "seed1_own",
            "evaluation": ev, "headline": headline(spec["kind"], ev)}
        print(f"evaluated {spec['name']} seed 1 on own split", flush=True)

    # 3b. All six checkpoints on the big test.
    for spec in MODELS:
        for seed, model in ((0, seed0_models[spec["name"]]),
                            (1, seed1_models[spec["name"]])):
            ev = (eval_jepa(model, *splits["big"]) if spec["kind"] == "jepa"
                  else eval_split(model, *splits["big"]))
            runs[f"{spec['name']}_seed{seed}_bigtest"] = {
                "model": spec["name"], "seed": seed,
                "eval_split": "bigtest", "evaluation": ev,
                "headline": headline(spec["kind"], ev)}
            print(f"evaluated {spec['name']} seed {seed} on big test",
                  flush=True)

    # 4. Bar reporting (reporting only -- S12/S13 verdicts stand).
    bars = PREREGISTRATION["bars_reported_not_rejudged"]
    armc_growth = {
        "original_seed0_published": pub["armC"]["drift_growth"],
        "seed1_own": runs["armC_seed1_own"]["headline"]["drift_growth"],
        "bigtest_seed0": runs["armC_seed0_bigtest"]["headline"]
        ["drift_growth"],
        "bigtest_seed1": runs["armC_seed1_bigtest"]["headline"]
        ["drift_growth"],
    }
    v6_bars = {
        "sharp_reversal": {
            "original_seed0_published": pub["v6"]["sharp_reversal"],
            "seed1_own": runs["v6_seed1_own"]["headline"]["sharp"]
            ["reversal"],
            "bigtest_seed0": runs["v6_seed0_bigtest"]["headline"]
            ["sharp"]["reversal"],
            "bigtest_seed1": runs["v6_seed1_bigtest"]["headline"]
            ["sharp"]["reversal"],
        },
        "sharp_mean_auc": {
            "original_seed0_published": pub["v6"]["sharp_auc_mean"],
            "seed1_own": runs["v6_seed1_own"]["headline"]["sharp"]
            ["auc_mean"],
            "bigtest_seed0": runs["v6_seed0_bigtest"]["headline"]
            ["sharp"]["auc_mean"],
            "bigtest_seed1": runs["v6_seed1_bigtest"]["headline"]
            ["sharp"]["auc_mean"],
        },
        "steady_drift_h8": {
            "original_seed0_published": pub["v6"]["steady_drift_h8"],
            "seed1_own": runs["v6_seed1_own"]["headline"]["steady"]
            ["drift"]["8"],
            "bigtest_seed0": runs["v6_seed0_bigtest"]["headline"]
            ["steady"]["drift"]["8"],
            "bigtest_seed1": runs["v6_seed1_bigtest"]["headline"]
            ["steady"]["drift"]["8"],
        },
        "steady_growth": {
            "original_seed0_published": pub["v6"]["steady_growth"],
            "seed1_own": runs["v6_seed1_own"]["headline"]["steady"]
            ["drift_growth"],
            "bigtest_seed0": runs["v6_seed0_bigtest"]["headline"]
            ["steady"]["drift_growth"],
            "bigtest_seed1": runs["v6_seed1_bigtest"]["headline"]
            ["steady"]["drift_growth"],
        },
    }
    bar_reporting = {
        "armC_drift_growth_vs_bar_20_max": {
            **armc_growth,
            "bigtest_same_side_both_seeds": same_side(
                [armc_growth["bigtest_seed0"], armc_growth["bigtest_seed1"]],
                bars["armC_drift_growth_max"], "max"),
            "bigtest_sides": {
                "seed0": side_of(armc_growth["bigtest_seed0"],
                                 bars["armC_drift_growth_max"], "max"),
                "seed1": side_of(armc_growth["bigtest_seed1"],
                                 bars["armC_drift_growth_max"], "max")},
        },
        "v6": {
            "sharp_reversal_vs_bar_0.85_min": {
                **v6_bars["sharp_reversal"],
                "bigtest_same_side_both_seeds": same_side(
                    [v6_bars["sharp_reversal"]["bigtest_seed0"],
                     v6_bars["sharp_reversal"]["bigtest_seed1"]],
                    bars["v6_sharp_reversal_min"], "min"),
            },
            "sharp_mean_auc_vs_bar_0.975_min": {
                **v6_bars["sharp_mean_auc"],
                "bigtest_same_side_both_seeds": same_side(
                    [v6_bars["sharp_mean_auc"]["bigtest_seed0"],
                     v6_bars["sharp_mean_auc"]["bigtest_seed1"]],
                    bars["v6_sharp_mean_auc_min"], "min"),
            },
            "steady_drift_h8_vs_bar_0.65_max": {
                **v6_bars["steady_drift_h8"],
                "bigtest_same_side_both_seeds": same_side(
                    [v6_bars["steady_drift_h8"]["bigtest_seed0"],
                     v6_bars["steady_drift_h8"]["bigtest_seed1"]],
                    bars["v6_steady_drift_h8_max"], "max"),
            },
            "steady_growth_vs_bar_20_max": {
                **v6_bars["steady_growth"],
                "bigtest_same_side_both_seeds": same_side(
                    [v6_bars["steady_growth"]["bigtest_seed0"],
                     v6_bars["steady_growth"]["bigtest_seed1"]],
                    bars["v6_steady_growth_max"], "max"),
            },
        },
    }

    # 5. Two-seed summaries on the big test (the new headline form).
    summaries = {}
    for spec in MODELS:
        h0 = runs[f"{spec['name']}_seed0_bigtest"]["headline"]
        h1 = runs[f"{spec['name']}_seed1_bigtest"]["headline"]
        if spec["kind"] == "jepa":
            pairs = {"auc_mean": (h0["auc_mean"], h1["auc_mean"]),
                     "reversal": (h0["reversal"], h1["reversal"]),
                     "drift_h8": (h0["drift"]["8"], h1["drift"]["8"]),
                     "drift_growth": (h0["drift_growth"],
                                      h1["drift_growth"])}
        else:
            pairs = {
                "sharp_auc_mean": (h0["sharp"]["auc_mean"],
                                   h1["sharp"]["auc_mean"]),
                "sharp_reversal": (h0["sharp"]["reversal"],
                                   h1["sharp"]["reversal"]),
                "steady_drift_h8": (h0["steady"]["drift"]["8"],
                                    h1["steady"]["drift"]["8"]),
                "steady_growth": (h0["steady"]["drift_growth"],
                                  h1["steady"]["drift_growth"]),
                "combined_reversal": (h0["combined"]["reversal"],
                                      h1["combined"]["reversal"]),
            }
        summaries[spec["name"]] = two_seed_summary(pairs)

    total_seconds = time.time() - t_start
    results = {
        "version": "tidyup-second-seeds-big-test",
        "preregistration": PREREGISTRATION,
        "bases": BASES,
        "split_sizes": {
            "original": "val 64+64, test 128+128 (32/type)",
            "seed1_own": "val 64+64, test 128+128 (32/type), bases "
                         "12000/13000",
            "big": "val 256+256 (64/type), test 512+512 (128/type), "
                   "bases 22000/23000",
        },
        "method": {
            "protocols": "S8 one-step (src.evaluate) and S9 rollout "
                         "(src.evaluate_rollout via "
                         "src.evaluate_v4.rollout_block); v6 exams "
                         "per S13 (src.evaluate_v6.onestep_block + "
                         "half views). Thresholds from the matching "
                         "validation split only, for every eval.",
            "seed1_training": "src.train with seed=1 and "
                              "data_base=11000 (new --data-base "
                              "support; default remains 1000+seed, "
                              "the historical value)",
            "hardware": f"{platform.machine()} CPU, torch threads="
                        f"{torch.get_num_threads()}, python "
                        f"{platform.python_version()}",
        },
        "sanity_seed0_original_vs_published": sanity,
        "published_reference": pub,
        "train_wall_seconds_seed1": train_seconds,
        "total_wall_seconds": total_seconds,
        "runs": runs,
        "bar_reporting": bar_reporting,
        "two_seed_bigtest_summaries": summaries,
    }
    out_path = ROOT / "results" / "tidyup_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\ntotal wall time: {total_seconds:.1f}s  "
          f"(seed-1 training: {sum(train_seconds.values()):.1f}s)")
    print(json.dumps(summaries, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true",
                    help="reuse existing artifacts/tidyup checkpoints")
    args = ap.parse_args()
    main(skip_train=args.skip_train)
