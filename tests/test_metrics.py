import numpy as np

from src.metrics import accuracy_at, auc, best_threshold


def test_auc_perfect_ranking_is_one():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert auc(scores, labels) == 1.0


def test_auc_reversed_ranking_is_zero():
    scores = np.array([0.8, 0.9, 0.1, 0.2])
    labels = np.array([0, 0, 1, 1])
    assert auc(scores, labels) == 0.0


def test_auc_random_is_near_half():
    rng = np.random.default_rng(0)
    scores = rng.random(4000)
    labels = rng.integers(0, 2, 4000)
    assert abs(auc(scores, labels) - 0.5) < 0.05


def test_auc_all_tied_is_half():
    scores = np.ones(10)
    labels = np.array([0] * 5 + [1] * 5)
    assert auc(scores, labels) == 0.5


def test_best_threshold_separates_separable_data():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    thr = best_threshold(scores, labels)
    assert accuracy_at(scores, labels, thr) == 1.0
