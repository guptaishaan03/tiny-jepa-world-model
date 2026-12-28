"""X-ray: what do the 64 numbers of the embedding note actually carry?

Diagnostic study (no training of any main model). v2 and v4 have the
same 64-d embedding note but opposite strengths -- v2 is sharp (one-step
AUC 0.986, reversal 0.91) and drifts (rollout error x44 by h=8); v4 is
steady (drift growth x6.8) and duller (reversal 0.62). Ishaan's
hypothesis: some of the 64 lines of the note are junk -- noise that
carries no physics but still gets guessed, wrongly, at every rollout
step -- so trimming them might cut drift without costing sharpness.
This module measures whether the embedding supports that:

  1. LINEAR PROBES. The simulator knows the true (x, y, vx, vy) of
     every frame. Ridge probes are fit on the VALIDATION possible
     clips (seed base 2000) from the frozen embeddings and evaluated
     on the TEST possible clips (seed base 3000):
       * position:  z_t            -> (x, y)
       * velocity:  z_t - z_{t-1}  -> (vx, vy)   (primary: the
                    difference is what a context=2 predictor can form)
       * velocity, context pair [z_{t-1}, z_t] -> (vx, vy) (secondary)
     Per-dimension importance is reported two ways: standardised
     multivariate probe weights, and univariate R^2 of each single
     dimension against each target.
  2. PER-DIM DRIFT. The v3 shared-start rollout is decomposed by
     dimension: which dims contribute the rollout error at h=1/4/8?
     The overlap between the high-drift dims and the high-importance
     dims is the direct answer to the trimming question.
  3. PER-DIM ABLATION (v2 checkpoint, NO retraining). Dims are set to
     their dataset mean (mean over validation possible embeddings --
     the value that carries no per-frame information; zero would be
     an arbitrary off-manifold value for a LayerNorm output) in
     groups: bottom-K by probe importance ("junk" candidates), top-K
     (control: should hurt), random-K (control), K in {8, 16, 32}.
     After each ablation we re-measure one-step detection (v2
     protocol, threshold from validation) and rollout drift at
     h=4/8 (v3 protocol) in the ablated embedding space -- dims are
     replaced everywhere they appear (context and target), which is
     what "the note no longer has those lines" means.

Splits/seeds are exactly v1-v4's. Probes are measurement, not tuning:
the ridge strength is fixed at alpha=1.0 before any test number is
seen, and detection thresholds follow the usual validation-only rule.

Usage:  python -m src.xray
Writes: results/xray_results.json and results/xray_per_dim.csv.
"""

from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .data import IMPOSSIBLE_TYPES, make_sequences
from .evaluate import build_split
from .metrics import auc, best_threshold
from .model import EMB_DIM, JEPA, context_windows

ROOT = Path(__file__).resolve().parent.parent
RIDGE_ALPHA = 1.0
HORIZONS = (1, 4, 8)
ABLATION_KS = (8, 16, 32)
DEAD_STD = 0.1  # per-dim std below this (on test possible) = near-constant
TARGETS_POS = ("x", "y")
TARGETS_VEL = ("vx", "vy")


# ---------------------------------------------------------------- probes

def ridge_fit(X: np.ndarray, Y: np.ndarray, alpha: float = RIDGE_ALPHA):
    """Standardised ridge regression. Returns a predict function and
    the standardised weight matrix (features x targets)."""
    x_mean, x_std = X.mean(axis=0), X.std(axis=0)
    x_std = np.where(x_std < 1e-8, 1.0, x_std)
    y_mean = Y.mean(axis=0)
    Xs = (X - x_mean) / x_std
    Yc = Y - y_mean
    d = X.shape[1]
    W = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(d), Xs.T @ Yc)

    def predict(Xnew: np.ndarray) -> np.ndarray:
        return (Xnew - x_mean) / x_std @ W + y_mean

    return predict, W


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-target R^2: (n_targets,)."""
    ss_res = ((y_true - y_pred) ** 2).sum(axis=0)
    ss_tot = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    return 1.0 - ss_res / np.where(ss_tot < 1e-12, np.nan, ss_tot)


def univariate_r2(x_fit: np.ndarray, y_fit: np.ndarray,
                  x_eval: np.ndarray, y_eval: np.ndarray) -> np.ndarray:
    """R^2 on the eval split of the best 1-d linear fit of each target
    on each single feature: returns (n_features, n_targets)."""
    out = np.empty((x_fit.shape[1], y_fit.shape[1]))
    for j in range(x_fit.shape[1]):
        xf = x_fit[:, j]
        var = xf.var()
        for k in range(y_fit.shape[1]):
            if var < 1e-12:
                out[j, k] = 0.0
                continue
            slope = np.cov(xf, y_fit[:, k], ddof=0)[0, 1] / var
            intercept = y_fit[:, k].mean() - slope * xf.mean()
            out[j, k] = r2_score(y_eval[:, k:k + 1],
                                 (slope * x_eval[:, j] + intercept)[:, None])[0]
    return out


def ranks(v: np.ndarray) -> np.ndarray:
    """Average ranks (0-based), ties get the mean rank (for Spearman)."""
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), dtype=np.float64)
    sv = v[order]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def topk_set(v: np.ndarray, k: int) -> set:
    return set(np.argsort(-v, kind="mergesort")[:k].tolist())


# ------------------------------------------------------------- data prep

def possible_frames_and_states(n: int, seed_base: int):
    """Possible clips + ground-truth states, generated exactly as
    build_split generates its possible portion (same call, same seed)."""
    frames, states_list = make_sequences("possible", n, seed=seed_base)
    states = np.stack(states_list)  # (n, T, 4): x, y, vx, vy
    return torch.from_numpy(frames), states


def load_model(path: Path, context: int = 2) -> JEPA:
    ckpt = torch.load(path, weights_only=False)
    model = JEPA(context=context)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def probe_block(model: JEPA, z_fit: np.ndarray, s_fit: np.ndarray,
                z_eval: np.ndarray, s_eval: np.ndarray) -> dict:
    """All probes for one checkpoint. z: (n, T, D) embeddings aligned
    with states s: (n, T, 4)."""
    out = {}
    # Position: single-frame embedding -> (x, y).
    Xf, Xe = z_fit.reshape(-1, EMB_DIM), z_eval.reshape(-1, EMB_DIM)
    Yf, Ye = s_fit.reshape(-1, 4)[:, :2], s_eval.reshape(-1, 4)[:, :2]
    pred_fn, W = ridge_fit(Xf, Yf)
    out["position_from_single_frame"] = {
        "r2": dict(zip(TARGETS_POS, r2_score(Ye, pred_fn(Xe)).tolist())),
        "probe_weights_std": W.tolist(),
        "univariate_r2": univariate_r2(Xf, Yf, Xe, Ye).tolist(),
    }
    # Velocity: embedding difference -> (vx, vy). Primary.
    Df = (z_fit[:, 1:] - z_fit[:, :-1]).reshape(-1, EMB_DIM)
    De = (z_eval[:, 1:] - z_eval[:, :-1]).reshape(-1, EMB_DIM)
    Vf, Ve = s_fit[:, 1:].reshape(-1, 4)[:, 2:], s_eval[:, 1:].reshape(-1, 4)[:, 2:]
    pred_fn, W = ridge_fit(Df, Vf)
    out["velocity_from_embedding_difference"] = {
        "r2": dict(zip(TARGETS_VEL, r2_score(Ve, pred_fn(De)).tolist())),
        "probe_weights_std": W.tolist(),
        "univariate_r2": univariate_r2(Df, Vf, De, Ve).tolist(),
    }
    # Velocity: context pair [z_{t-1}, z_t] -> (vx, vy). Secondary.
    Pf = np.concatenate([z_fit[:, :-1], z_fit[:, 1:]], axis=-1).reshape(-1, 2 * EMB_DIM)
    Pe = np.concatenate([z_eval[:, :-1], z_eval[:, 1:]], axis=-1).reshape(-1, 2 * EMB_DIM)
    pred_fn, _ = ridge_fit(Pf, Vf)
    out["velocity_from_context_pair"] = {
        "r2": dict(zip(TARGETS_VEL, r2_score(Ve, pred_fn(Pe)).tolist())),
    }
    return out


def importance_scores(probes: dict) -> dict:
    """Per-dim importance from the univariate R^2 tables."""
    pos = np.array(probes["position_from_single_frame"]["univariate_r2"])
    vel = np.array(probes["velocity_from_embedding_difference"]["univariate_r2"])
    imp_pos = pos.mean(axis=1)
    imp_vel = vel.mean(axis=1)
    return {"position": imp_pos, "velocity": imp_vel,
            "all": (imp_pos + imp_vel) / 2.0,
            "pos_table": pos, "vel_table": vel}


# ---------------------------------------------------------------- drift

def drift_per_dim(model: JEPA, z: torch.Tensor) -> dict:
    """Per-dim rollout MSE at HORIZONS, v3 shared-start protocol
    (starts 1..7 shared across horizons), averaged over clips/starts.
    z: (B, T, D) true embeddings of possible clips."""
    preds = model.rollout(z, max(HORIZONS))          # (B, S, H, D)
    starts = list(range(model.context - 1, z.shape[1] - max(HORIZONS)))
    targets = torch.stack(
        [torch.stack([z[:, i + h + 1] for i in starts], dim=1)
         for h in range(max(HORIZONS))], dim=2)      # (B, S, H, D)
    per_dim = ((preds - targets) ** 2).mean(dim=(0, 1)).numpy()  # (H, D)
    return {h: per_dim[h - 1] for h in HORIZONS}


# ------------------------------------------------------------- ablation

def ablate_z(z: torch.Tensor, dims, mean_vec: torch.Tensor) -> torch.Tensor:
    """Replace the given dims of every embedding with the dataset mean
    (per-dim), everywhere the embedding appears."""
    z = z.clone()
    if len(dims):
        idx = torch.tensor(list(dims), dtype=torch.long)
        z[..., idx] = mean_vec[idx]
    return z


def surprise_from_z(model: JEPA, z: torch.Tensor) -> np.ndarray:
    """Full-clip mean surprise computed from (possibly ablated)
    embeddings: the v2 scorer, applied in the given embedding space."""
    with torch.no_grad():
        ctx = context_windows(z, model.context)
        pred = model.predict_next(ctx.reshape(-1, ctx.shape[-1]))
        pred = pred.reshape(z.shape[0], z.shape[1] - model.context, -1)
        err = ((pred - z[:, model.context:]) ** 2).mean(dim=-1)
    return err.mean(dim=-1).numpy()


def drift_from_z(model: JEPA, z: torch.Tensor, horizons=HORIZONS) -> dict:
    """Shared-start rollout error (mean over dims/clips/starts) at the
    given horizons, from (possibly ablated) embeddings -- the v3
    drift protocol."""
    preds = model.rollout(z, max(horizons))
    starts = list(range(model.context - 1, z.shape[1] - max(horizons)))
    targets = torch.stack(
        [torch.stack([z[:, i + h + 1] for i in starts], dim=1)
         for h in range(max(horizons))], dim=2)
    err = ((preds - targets) ** 2).mean(dim=-1)      # (B, S, H)
    per_h = err.mean(dim=(0, 1)).numpy()
    return {h: float(per_h[h - 1]) for h in horizons}


def ablation_block(model: JEPA, z_val: torch.Tensor, z_test: torch.Tensor,
                   labels_val: np.ndarray, labels_test: np.ndarray,
                   types_test: np.ndarray, mean_vec: torch.Tensor,
                   importance: np.ndarray) -> list:
    """Baseline (no ablation) + bottom/top/random-K ablations."""
    rng = np.random.default_rng(0)
    order = np.argsort(importance, kind="mergesort")  # ascending
    z_test_possible = z_test[labels_test == 0]

    def measure(zv, zt, zt_poss):
        val_scores = surprise_from_z(model, zv)
        test_scores = surprise_from_z(model, zt)
        thr = best_threshold(val_scores, labels_val)
        pred = (test_scores > thr).astype(int)
        rev = types_test == "reversal"
        drift = drift_from_z(model, zt_poss, horizons=(4, 8))
        return {
            "auc": auc(test_scores, labels_test),
            "threshold_from_validation": float(thr),
            "overall_detection": float(pred[labels_test == 1].mean()),
            "false_alarm_rate": float(pred[labels_test == 0].mean()),
            "reversal_detection": float(pred[rev].mean()),
            "drift_h4": drift[4],
            "drift_h8": drift[8],
        }

    rows = [{"group": "none", "k": 0, "dims": [],
             **measure(z_val, z_test, z_test_possible)}]
    for k in ABLATION_KS:
        groups = {
            "bottom": order[:k].tolist(),
            "top": order[-k:].tolist(),
            "random": rng.choice(EMB_DIM, size=k, replace=False).tolist(),
        }
        for name, dims in groups.items():
            rows.append({"group": name, "k": k,
                         "dims": sorted(int(d) for d in dims),
                         **measure(ablate_z(z_val, dims, mean_vec),
                                   ablate_z(z_test, dims, mean_vec),
                                   ablate_z(z_test_possible, dims, mean_vec))})
    return rows


# ----------------------------------------------------------------- main

def main(results_path: Path = ROOT / "results" / "xray_results.json",
         per_dim_path: Path = ROOT / "results" / "xray_per_dim.csv"):
    torch.set_num_threads(4)
    models = {
        "v2": load_model(ROOT / "artifacts" / "v2" / "model.pt"),
        "v4": load_model(ROOT / "artifacts" / "v4" / "model.pt"),
    }
    # Probe fit/eval data: possible clips only, val base 2000 / test 3000.
    val_frames_p, val_states = possible_frames_and_states(64, 2000)
    test_frames_p, test_states = possible_frames_and_states(128, 3000)
    # Detection splits (v2 protocol, via build_split).
    val_frames, val_labels, _ = build_split(64, 16, seed_base=2000)
    test_frames, test_labels, test_types = build_split(128, 32, seed_base=3000)

    t0 = time.time()
    results = {
        "study": "xray-embedding-diagnostic",
        "method": {
            "probes": "ridge regression, alpha=1.0 fixed in advance; "
                      "features standardised on the fit split; fit on "
                      "validation possible clips (64 clips, seed base "
                      "2000), evaluated on test possible clips (128 "
                      "clips, seed base 3000); position from the "
                      "single-frame embedding z_t, velocity primarily "
                      "from the embedding difference z_t - z_{t-1} "
                      "(context pair reported as secondary)",
            "per_dim_importance": "univariate R^2 of each single dim "
                                  "against each target (fit on val, "
                                  "R^2 on test), plus standardised "
                                  "multivariate probe weights (in JSON)",
            "drift_per_dim": "v3 shared-start rollout protocol "
                             "(starts 1..7), squared error decomposed "
                             "by dimension, test possible clips",
            "ablation": "v2 checkpoint, no retraining; dims set to "
                        "their per-dim mean over validation possible "
                        "embeddings, everywhere the embedding appears "
                        "(context and target); groups bottom/top/random "
                        "by probe importance, K in {8, 16, 32}, random "
                        "groups drawn with rng seed 0; one-step "
                        "detection = v2 protocol (threshold from "
                        "validation), drift = v3 protocol h=4/8 on "
                        "test possible clips",
            "dead_dim": f"per-dim std < {DEAD_STD} across test "
                        "possible frames",
            "splits": "identical seeds to v1-v4 (train 1000, val "
                      "2000, test 3000); test never used for any "
                      "fitting or threshold choice",
            "hardware": f"{platform.machine()} CPU, torch threads="
                        f"{torch.get_num_threads()}, python "
                        f"{platform.python_version()}",
        },
        "checkpoints": {},
    }

    per_dim_rows = []
    drift_tables, imp_tables = {}, {}
    for name, model in models.items():
        z_fit = model.encode_sequence(val_frames_p).numpy()
        z_test_p = model.encode_sequence(test_frames_p).numpy()
        probes = probe_block(model, z_fit, val_states, z_test_p, test_states)
        imp = importance_scores(probes)
        drift = drift_per_dim(model, torch.from_numpy(z_test_p))
        std = z_test_p.reshape(-1, EMB_DIM).std(axis=0)
        drift_tables[name], imp_tables[name] = drift, imp
        results["checkpoints"][name] = {
            "probes": {
                block: ({"r2": v["r2"]} if block == "velocity_from_context_pair"
                        else {"r2": v["r2"],
                              "univariate_r2": v["univariate_r2"],
                              "probe_weights_std": v["probe_weights_std"]})
                for block, v in probes.items()},
            "importance": {k: imp[k].tolist()
                           for k in ("position", "velocity", "all")},
            "dim_std_test_possible": std.tolist(),
            "dead_dims_std_lt_0.1": int((std < DEAD_STD).sum()),
            "dim_std_min": float(std.min()),
            "dim_std_median": float(np.median(std)),
            "drift_per_dim": {str(h): drift[h].tolist() for h in HORIZONS},
            "drift_total": {str(h): float(drift[h].mean()) for h in HORIZONS},
        }
        for d in range(EMB_DIM):
            per_dim_rows.append({
                "dim": d, "checkpoint": name,
                "std_test_possible": float(std[d]),
                "univ_r2_x": float(imp["pos_table"][d, 0]),
                "univ_r2_y": float(imp["pos_table"][d, 1]),
                "univ_r2_vx": float(imp["vel_table"][d, 0]),
                "univ_r2_vy": float(imp["vel_table"][d, 1]),
                "importance_all": float(imp["all"][d]),
                **{f"drift_h{h}": float(drift[h][d]) for h in HORIZONS},
            })

    # Overlap: importance vs drift (the trimming question).
    overlap = {}
    for name in models:
        imp, drift = imp_tables[name], drift_tables[name]
        for h in (4, 8):
            overlap[f"{name}_h{h}"] = {
                "spearman_importance_all_vs_drift": spearman(imp["all"], drift[h]),
                "spearman_importance_velocity_vs_drift": spearman(imp["velocity"], drift[h]),
                "top10_overlap_importance_all_vs_drift":
                    len(topk_set(imp["all"], 10) & topk_set(drift[h], 10)),
                "top10_overlap_importance_velocity_vs_drift":
                    len(topk_set(imp["velocity"], 10) & topk_set(drift[h], 10)),
                "top10_drift_share": float(np.sort(drift[h])[-10:].sum() / drift[h].sum()),
                "top10_importance_dims": sorted(topk_set(imp["all"], 10)),
                "top10_drift_dims": sorted(topk_set(drift[h], 10)),
            }
    # Did v4 move the velocity information?
    overlap["v2_vs_v4_velocity_importance"] = {
        "spearman": spearman(imp_tables["v2"]["velocity"],
                             imp_tables["v4"]["velocity"]),
        "top10_overlap": len(topk_set(imp_tables["v2"]["velocity"], 10)
                             & topk_set(imp_tables["v4"]["velocity"], 10)),
        "top10_velocity_dims_v2": sorted(topk_set(imp_tables["v2"]["velocity"], 10)),
        "top10_velocity_dims_v4": sorted(topk_set(imp_tables["v4"]["velocity"], 10)),
    }
    overlap["v2_vs_v4_position_importance"] = {
        "spearman": spearman(imp_tables["v2"]["position"],
                             imp_tables["v4"]["position"]),
        "top10_overlap": len(topk_set(imp_tables["v2"]["position"], 10)
                             & topk_set(imp_tables["v4"]["position"], 10)),
    }
    results["overlap"] = overlap

    # Ablation on the v2 checkpoint.
    v2 = models["v2"]
    z_val = v2.encode_sequence(val_frames)
    z_test = v2.encode_sequence(test_frames)
    z_fit_np = v2.encode_sequence(val_frames_p).numpy()
    mean_vec = torch.from_numpy(
        z_fit_np.reshape(-1, EMB_DIM).mean(axis=0).astype(np.float32))
    results["ablation_v2"] = ablation_block(
        v2, z_val, z_test, val_labels, test_labels, test_types,
        mean_vec, imp_tables["v2"]["all"])

    results["eval_wall_seconds"] = time.time() - t0
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2))
    with per_dim_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_dim_rows[0].keys()))
        w.writeheader()
        w.writerows(per_dim_rows)

    # Console summary.
    for name in models:
        cp = results["checkpoints"][name]
        print(f"\n== {name} ==  dead dims: {cp['dead_dims_std_lt_0.1']}  "
              f"std min/median: {cp['dim_std_min']:.3f}/{cp['dim_std_median']:.3f}")
        for block in ("position_from_single_frame",
                      "velocity_from_embedding_difference",
                      "velocity_from_context_pair"):
            r2 = cp["probes"][block]["r2"]
            print(f"  {block:<38} " +
                  "  ".join(f"{k}={v:.3f}" for k, v in r2.items()))
    print("\nOverlap (importance vs drift):")
    for k, v in overlap.items():
        print(f"  {k}: {v}")
    print("\nAblation (v2, no retraining):")
    for row in results["ablation_v2"]:
        print(f"  {row['group']:<6} K={row['k']:>2}  AUC {row['auc']:.3f}  "
              f"reversal {row['reversal_detection']:.2f}  "
              f"detect {row['overall_detection']:.3f}  "
              f"FA {row['false_alarm_rate']:.3f}  "
              f"drift h4 {row['drift_h4']:.4f}  h8 {row['drift_h8']:.4f}")
    print(f"\nwall time: {results['eval_wall_seconds']:.1f}s")
    return results


if __name__ == "__main__":
    main()
