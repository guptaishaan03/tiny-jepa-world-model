"""Tests for the S15 tidy-up study machinery: split-base accounting
(disjointness is the whole point of the study), the bar-side reading
helpers, the historical training-data default, and a tiny end-to-end
training run on an explicit data base."""

import json

import numpy as np
import torch

from src.data import IMPOSSIBLE_TYPES, make_sequences
from src.evaluate import build_split
from src.tidyup import BASES, same_side, side_of
from src.train import train


def _all_bases():
    """Every generation base used anywhere in the project, including
    the per-type offsets build_split/make_sequences derive."""
    bases = []
    for group in BASES.values():
        bases += list(group.values())
    bases += [1000]  # seed-0 training base (1000 + seed 0)
    return bases


def test_bases_pairwise_disjoint_windows():
    # build_split uses base (possible), base+100+i (per type) and
    # training uses base alone; windows of 200 must not overlap.
    bases = sorted(set(_all_bases()))
    for a, b in zip(bases, bases[1:]):
        assert b - a >= 200, f"bases {a} and {b} too close"


def test_big_split_sizes():
    frames, labels, types = build_split(512, 128,
                                        seed_base=BASES["big"]["test"])
    assert frames.shape[0] == 1024
    assert int((labels == 0).sum()) == 512
    for kind in IMPOSSIBLE_TYPES:
        assert int((types == kind).sum()) == 128
    vframes, vlabels, _ = build_split(256, 64,
                                      seed_base=BASES["big"]["val"])
    assert vframes.shape[0] == 512
    assert int((vlabels == 0).sum()) == 256


def test_big_split_disjoint_from_original_clips():
    # Same generator, different base -> different clips (no overlap
    # by construction); check the first frames actually differ.
    a, _ = make_sequences("possible", 8, seed=BASES["original"]["test"])
    b, _ = make_sequences("possible", 8, seed=BASES["big"]["test"])
    assert not np.array_equal(a, b)


def test_side_of_directions():
    assert side_of(0.9, 0.85, "min") == "pass"
    assert side_of(0.8, 0.85, "min") == "fail"
    assert side_of(0.5, 0.65, "max") == "pass"
    assert side_of(0.9, 0.65, "max") == "fail"
    try:
        side_of(1.0, 1.0, "sideways")
    except ValueError:
        pass
    else:
        raise AssertionError("bad direction must raise")


def test_same_side_reading_rule():
    # Both below a min bar -> holds (as a miss). Both above -> holds.
    assert same_side([0.80, 0.83], 0.85, "min")
    assert same_side([0.90, 0.86], 0.85, "min")
    # One either side -> flips.
    assert not same_side([0.84, 0.86], 0.85, "min")
    assert not same_side([19.0, 21.0], 20.0, "max")
    assert same_side([21.4, 23.0], 20.0, "max")


def test_train_data_base_default_is_historical(tmp_path):
    # Default (no data_base): base = 1000 + seed. A 1-epoch run must
    # record that, and an explicit base must be recorded verbatim.
    log = train(epochs=1, n_train=64, seed=3, context=2,
                out_dir=tmp_path / "a")
    assert log["data_base"] == 1003
    ckpt = torch.load(tmp_path / "a" / "model.pt", weights_only=False)
    assert ckpt["data_base"] == 1003
    log2 = train(epochs=1, n_train=64, seed=1, context=2,
                 data_base=11000, out_dir=tmp_path / "b")
    assert log2["data_base"] == 11000
    saved = json.loads((tmp_path / "b" / "train_log.json").read_text())
    assert saved["seed"] == 1 and saved["data_base"] == 11000
