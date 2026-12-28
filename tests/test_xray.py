"""Tests for the X-ray diagnostic (src/xray.py): probes, ablation.

The probe test uses a SYNTHETIC known mapping (embeddings built as a
fixed random linear map of the true state, plus a pure-noise dim), so
the correct answer is known before the code runs: the probe must
recover the state, and the noise dim must rank last in importance.
"""

import numpy as np
import torch

from src.model import JEPA
from src.xray import (ablate_z, drift_from_z, importance_scores,
                      probe_block, ridge_fit, r2_score, spearman,
                      surprise_from_z, univariate_r2)

rng_global = np.random.default_rng(7)


def _synthetic_embeddings(n_clips=24, t=16, seed=3):
    """z = state @ A (fixed map) with one appended noise dim."""
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(n_clips, t, 4))
    A = rng.normal(size=(4, 8))
    z = states @ A
    noise = rng.normal(size=(n_clips, t, 1))
    z = np.concatenate([z, noise], axis=-1).astype(np.float32)
    return z, states


def test_ridge_probe_recovers_known_mapping():
    z, states = _synthetic_embeddings()
    # probe_block is written for EMB_DIM=64; exercise its pieces via
    # ridge_fit directly on the synthetic 9-d embeddings.
    X = z.reshape(-1, z.shape[-1])
    Y = states.reshape(-1, 4)[:, :2]
    predict, W = ridge_fit(X[:200], Y[:200], alpha=1.0)
    r2 = r2_score(Y[200:], predict(X[200:]))
    assert (r2 > 0.9).all(), r2
    assert W.shape == (z.shape[-1], 2)


def test_univariate_r2_flags_noise_dim_last():
    z, states = _synthetic_embeddings()
    X = z.reshape(-1, z.shape[-1])
    Y = states.reshape(-1, 4)[:, :2]
    half = len(X) // 2
    uni = univariate_r2(X[:half], Y[:half], X[half:], Y[half:])
    imp = uni.mean(axis=1)
    # The appended noise dim (index -1) must be the least important.
    assert int(np.argmin(imp)) == z.shape[-1] - 1
    assert imp[-1] < 0.1


def test_spearman_perfect_and_reversed():
    a = np.arange(10, dtype=float)
    assert abs(spearman(a, a) - 1.0) < 1e-9
    assert abs(spearman(a, a[::-1]) + 1.0) < 1e-9


def test_ablate_z_uses_dataset_mean_not_zero():
    torch.manual_seed(0)
    z = torch.randn(4, 6, 8)
    mean_vec = torch.arange(8, dtype=torch.float32) + 10.0  # no zeros
    out = ablate_z(z, dims=[1, 5], mean_vec=mean_vec)
    assert torch.allclose(out[..., 1], mean_vec[1].expand(4, 6))
    assert torch.allclose(out[..., 5], mean_vec[5].expand(4, 6))
    # Untouched dims are bit-identical, input tensor is not mutated.
    keep = [0, 2, 3, 4, 6, 7]
    assert torch.equal(out[..., keep], z[..., keep])
    assert not torch.allclose(z[..., 1], mean_vec[1].expand(4, 6))


def test_ablation_accounting_groups():
    imp = np.linspace(0.0, 1.0, 64)
    order = np.argsort(imp, kind="mergesort")
    bottom, top = order[:16].tolist(), order[-16:].tolist()
    assert len(bottom) == len(top) == 16
    assert not set(bottom) & set(top)
    assert bottom == list(range(16)) and top == list(range(48, 64))


def test_xray_scorers_run_on_tiny_model():
    torch.manual_seed(0)
    model = JEPA(context=2)
    model.eval()
    frames = torch.rand(3, 16, 1, 32, 32)
    z = model.encode_sequence(frames)
    s = surprise_from_z(model, z)
    assert s.shape == (3,) and np.isfinite(s).all()
    d = drift_from_z(model, z, horizons=(4, 8))
    assert set(d) == {4, 8} and all(np.isfinite(v) and v >= 0
                                    for v in d.values())
    # No-ablation surprise_from_z must equal the model's own scorer.
    assert np.allclose(s, model.surprise(frames).numpy(), atol=1e-6)
