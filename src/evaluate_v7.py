"""v7 evaluation: two pre-registered exams for the masked model.

PRE-REGISTRATION (written before the v7 model was trained; the same
text is REPORT.md S16.1):

  Exam (a) MASKED-SURPRISE. For each eval clip and each frame position
  t, hide frame t alone, predict its embedding from the other 15
  frames, error at t = surprise; clip scores are the mean / max over
  t. Splits: the ORIGINAL test (val base 2000 / test base 3000,
  128 + 128) and the S15 BIG test (enlarged val base 22000, 256+256 /
  test base 23000, 512+512); thresholds from the matching validation
  split only, per split.

  Exam (b) FROZEN-NOTE (headline). Freeze the v7 encoder, train a
  fresh standard context-2 one-step predictor (v2 predictor recipe:
  Predictor architecture, Adam 2e-3, 30 epochs, batch 64, seed 0) on
  its embeddings of the standard base-1000 training clips, then run
  the S8 one-step exam + S9 rollout protocols on the original test
  and the big test. CONTROL: the identical exam on the frozen v2
  encoder (artifacts/v2/model.pt) -- same reader, v2's note. The
  control also sanity-checks the exam itself: it should land near
  v2's published numbers (AUC 0.986 / h8 drift 0.922 original test;
  0.991 / 0.879 big test, S15), the expected gap being that v2's own
  predictor co-adapted with its encoder during v2 training while the
  control's reader is trained afterwards on the frozen note.

  BARS (declared in advance, S15.5 discipline -- stable quantities
  only; per-type rates and probes are reporting-only):
    (i)  masked-surprise AUC (mean scorer, big test) >= 0.975
    (ii) frozen-note v7: one-step AUC (mean scorer, big test)
         >= 0.975 AND rollout drift at h=8 (big test) <= 0.65
  The bars are not moved after the results are seen.

  Probes (reporting only): S11 X-ray ridge probes (alpha=1.0, fit on
  validation possible clips base 2000, R^2 on test possible clips
  base 3000) on the v7 embeddings -- position from a single frame,
  velocity from the embedding difference -- plus per-dim embedding
  std (collapse check).

Usage:  python -m src.evaluate_v7
Writes: results/v7_results.json; frozen-note reader checkpoints
        under artifacts/v7/. The v7 model checkpoint and all prior
        results/checkpoints are read, never written.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .data import make_sequences
from .evaluate import build_split, summarise as summarise_onestep, surprises
from .evaluate_v4 import load_model as load_jepa, rollout_block
from .evaluate_v6 import onestep_block
from .masked import FrozenNote, MaskedJEPA, train_fresh_predictor
from .model import count_parameters
from .xray import possible_frames_and_states, probe_block

ROOT = Path(__file__).resolve().parent.parent

PREREGISTRATION = {
    "task": "masked prediction: one contiguous block of 3-6 frames "
            "hidden per training clip; predict the hidden frames' "
            "embeddings from the visible context (transformer "
            "sequence model, learned mask token + positional "
            "embeddings); MSE to stop-gradient encoder embeddings + "
            "VICReg variance hinge; NO EMA target encoder (declared "
            "deviation, REPORT S16.1)",
    "fixed": "world, CNN encoder architecture, 64-d embedding, 512 "
             "train clips (base 1000), 30 epochs, Adam 2e-3, batch "
             "64, seed 0 -- the v2 recipe; only the task changes",
    "exam_a_masked_surprise": "hide each frame position alone, "
                              "predict its embedding from the other "
                              "15; clip score = mean / max error over "
                              "positions; original test (bases "
                              "2000/3000) and S15 big test (bases "
                              "22000/23000), thresholds from the "
                              "matching validation split only",
    "exam_b_frozen_note": "fresh context-2 Predictor (v2 recipe) "
                          "trained on each FROZEN encoder's "
                          "embeddings of the base-1000 training "
                          "clips; S8 one-step + S9 rollout protocols "
                          "on original and big tests; encoders: v7 "
                          "(candidate) and v2 (control)",
    "bars": {
        "masked_surprise_auc_mean_bigtest_min": 0.975,
        "frozen_note_v7_auc_mean_bigtest_min": 0.975,
        "frozen_note_v7_drift_h8_bigtest_max": 0.65,
    },
    "reporting_only": "per-type detection rates, probe R^2, "
                      "embedding std, all max-scorer and "
                      "original-split numbers",
}


def load_masked(path: Path) -> MaskedJEPA:
    ckpt = torch.load(path, weights_only=False)
    model = MaskedJEPA()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def drift_of(roll_block: list) -> dict:
    return {e["horizon"]: e["drift_shared_starts"]
            ["rollout_mean_error_possible"] for e in roll_block}


def frozen_note_exam(name: str, encoder, train_frames, splits: dict,
                     save_dir: Path) -> dict:
    predictor, info = train_fresh_predictor(encoder, train_frames)
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": predictor.state_dict(),
                "encoder": name, "train_info": info},
               save_dir / f"frozen_note_{name}_predictor.pt")
    note = FrozenNote(encoder, predictor)
    out = {"reader_training": info,
           "params_reader": count_parameters(predictor)}
    for split_name, (val, test) in splits.items():
        val_frames, val_labels, _ = val
        test_frames, test_labels, test_types = test
        onestep = onestep_block(note, val_frames, val_labels,
                                test_frames, test_labels, test_types)
        roll = rollout_block(note, val_frames, val_labels, test_frames,
                             test_labels, test_types)
        drift = drift_of(roll)
        out[split_name] = {
            "onestep": onestep,
            "rollout": roll,
            "headline": {
                "auc_mean": onestep[0]["auc"],
                "auc_max": onestep[1]["auc"],
                "reversal": onestep[0]["per_type"]["reversal"]
                ["detection_rate"],
                "overall_detection":
                    onestep[0]["overall_impossible_detection_rate"],
                "false_alarm":
                    onestep[0]["false_alarm_rate_on_possible"],
                "drift": {str(h): drift[h] for h in (1, 2, 4, 8)},
            },
        }
        print(f"frozen-note {name} [{split_name}]: AUC "
              f"{onestep[0]['auc']:.3f}  reversal "
              f"{onestep[0]['per_type']['reversal']['detection_rate']:.2f}"
              f"  drift h8 {drift[8]:.3f}", flush=True)
    return out


def main(v7_path: Path = ROOT / "artifacts" / "v7" / "model.pt",
         v2_path: Path = ROOT / "artifacts" / "v2" / "model.pt",
         results_path: Path = ROOT / "results" / "v7_results.json"):
    torch.set_num_threads(4)
    t0 = time.time()
    model = load_masked(v7_path)
    # Count BEFORE exam (b): train_fresh_predictor freezes the
    # encoder it is handed (the v7 exam passes model.encoder), and
    # count_parameters counts requires_grad params only -- counting
    # afterwards would silently drop the frozen encoder.
    n_params = count_parameters(model)
    train_log = json.loads(
        (ROOT / "artifacts" / "v7" / "train_log.json").read_text())

    splits = {
        "original": (build_split(64, 16, seed_base=2000),
                     build_split(128, 32, seed_base=3000)),
        "bigtest": (build_split(256, 64, seed_base=22000),
                    build_split(512, 128, seed_base=23000)),
    }

    # ---- Exam (a): masked surprise ----------------------------------
    masked_exam = {}
    for split_name, (val, test) in splits.items():
        val_frames, val_labels, _ = val
        test_frames, test_labels, test_types = test
        rows = [
            summarise_onestep(
                "masked_jepa",
                surprises(model, val_frames), val_labels,
                surprises(model, test_frames), test_labels, test_types),
            summarise_onestep(
                "masked_jepa_max",
                surprises(model, val_frames, fn="surprise_max"),
                val_labels,
                surprises(model, test_frames, fn="surprise_max"),
                test_labels, test_types),
        ]
        masked_exam[split_name] = rows
        print(f"masked-surprise [{split_name}]: AUC mean "
              f"{rows[0]['auc']:.3f} / max {rows[1]['auc']:.3f}  "
              f"detect {rows[0]['overall_impossible_detection_rate']:.3f}"
              f"  false-alarm "
              f"{rows[0]['false_alarm_rate_on_possible']:.3f}", flush=True)

    # ---- Exam (b): frozen notes --------------------------------------
    train_frames = torch.from_numpy(
        make_sequences("possible", 512, seed=1000)[0])
    v2 = load_jepa(v2_path)
    frozen = {
        "v7": frozen_note_exam("v7", model.encoder, train_frames,
                               splits, ROOT / "artifacts" / "v7"),
        "v2_control": frozen_note_exam("v2_control", v2.encoder,
                                       train_frames, splits,
                                       ROOT / "artifacts" / "v7"),
    }

    # ---- Probes + collapse check (reporting only) --------------------
    val_p_frames, val_p_states = possible_frames_and_states(64, 2000)
    test_p_frames, test_p_states = possible_frames_and_states(128, 3000)
    z_fit = model.encode_sequence(val_p_frames).numpy()
    z_eval = model.encode_sequence(test_p_frames).numpy()
    pb = probe_block(model, z_fit, val_p_states, z_eval, test_p_states)
    probes = {
        "position_r2": pb["position_from_single_frame"]["r2"],
        "velocity_from_difference_r2":
            pb["velocity_from_embedding_difference"]["r2"],
        "velocity_from_context_pair_r2":
            pb["velocity_from_context_pair"]["r2"],
    }
    std = z_eval.reshape(-1, z_eval.shape[-1]).std(axis=0)
    emb_stats = {"per_dim_std_mean": float(std.mean()),
                 "per_dim_std_min": float(std.min()),
                 "per_dim_std_max": float(std.max()),
                 "n_dims_std_below_0.1": int((std < 0.1).sum())}
    print(f"probes v7: position R2 {probes['position_r2']}  "
          f"velocity-diff R2 {probes['velocity_from_difference_r2']}  "
          f"emb std mean {emb_stats['per_dim_std_mean']:.3f} "
          f"min {emb_stats['per_dim_std_min']:.3f}", flush=True)

    # ---- Bars ---------------------------------------------------------
    bars = PREREGISTRATION["bars"]
    fn_v7_big = frozen["v7"]["bigtest"]["headline"]
    bar_results = {
        "masked_surprise_auc_mean_bigtest": {
            "value": masked_exam["bigtest"][0]["auc"],
            "bar": bars["masked_surprise_auc_mean_bigtest_min"],
            "pass": bool(masked_exam["bigtest"][0]["auc"]
                         >= bars["masked_surprise_auc_mean_bigtest_min"]),
        },
        "frozen_note_v7_auc_mean_bigtest": {
            "value": fn_v7_big["auc_mean"],
            "bar": bars["frozen_note_v7_auc_mean_bigtest_min"],
            "pass": bool(fn_v7_big["auc_mean"]
                         >= bars["frozen_note_v7_auc_mean_bigtest_min"]),
        },
        "frozen_note_v7_drift_h8_bigtest": {
            "value": fn_v7_big["drift"]["8"],
            "bar": bars["frozen_note_v7_drift_h8_bigtest_max"],
            "pass": bool(fn_v7_big["drift"]["8"]
                         <= bars["frozen_note_v7_drift_h8_bigtest_max"]),
        },
    }
    for k, v in bar_results.items():
        print(f"bar {k}: {v['value']:.3f} vs {v['bar']} -> "
              f"{'PASS' if v['pass'] else 'FAIL'}", flush=True)

    results = {
        "version": "v7-masked-prediction",
        "preregistration": PREREGISTRATION,
        "params": n_params,
        "training": train_log,
        "method": {
            "exam_a": "single-frame masked surprise (see module "
                      "docstring); summarised with src.evaluate."
                      "summarise (threshold from the matching "
                      "validation split)",
            "exam_b": "fresh context-2 predictor on frozen "
                      "embeddings (src.masked.train_fresh_predictor); "
                      "one-step via src.evaluate_v6.onestep_block, "
                      "rollout via src.evaluate_v4.rollout_block -- "
                      "the S8/S9 protocols unchanged",
            "probes": "S11 X-ray ridge probes (src.xray.probe_block), "
                      "alpha=1.0, fit on validation possible clips "
                      "(base 2000), R^2 on test possible clips "
                      "(base 3000)",
            "splits": "original: val 64+64 (base 2000), test 128+128 "
                      "(base 3000); big: val 256+256 (base 22000), "
                      "test 512+512, 128/type (base 23000)",
            "hardware": f"{platform.machine()} CPU, torch threads="
                        f"{torch.get_num_threads()}, python "
                        f"{platform.python_version()}",
        },
        "eval_wall_seconds": time.time() - t0,
        "exam_a_masked_surprise": masked_exam,
        "exam_b_frozen_note": frozen,
        "probes_v7": probes,
        "embedding_std_test_possible": emb_stats,
        "bars": bar_results,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2))
    print(f"\ntotal eval wall time: {results['eval_wall_seconds']:.1f}s")
    return results


if __name__ == "__main__":
    main()
