"""Metrics, implemented from scratch (no sklearn dependency).

Convention: higher surprise = more likely impossible. Labels: 1 = impossible,
0 = possible.
"""

from __future__ import annotations

import numpy as np


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic.

    AUC = P(score of a random impossible > score of a random possible),
    with ties counting 0.5. Perfect ranking -> 1.0, chance -> ~0.5.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("AUC needs at least one sample of each class")
    # Rank-based computation, ties get average ranks.
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    rank_of_sorted = np.empty(len(scores), dtype=np.float64)
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        rank_of_sorted[i:j + 1] = (i + j) / 2.0 + 1.0  # 1-based average rank
        i = j + 1
    ranks[order] = rank_of_sorted
    rank_sum_pos = ranks[labels == 1].sum()
    n_pos, n_neg = len(pos), len(neg)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold (predict impossible if score > threshold) maximising
    accuracy. Intended for use on a VALIDATION split only."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    candidates = np.unique(scores)
    # Candidate thresholds: midpoints between sorted unique scores, plus
    # one below the minimum.
    mids = (candidates[:-1] + candidates[1:]) / 2.0
    candidates = np.concatenate([[candidates[0] - 1e-9], mids])
    best_t, best_acc = candidates[0], -1.0
    for t in candidates:
        acc = float(((scores > t).astype(int) == labels).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_t


def accuracy_at(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    return float(((scores > threshold).astype(int) == labels).mean())
