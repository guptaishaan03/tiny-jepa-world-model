"""Tests for the v5 gentle-dose sweep: the pre-registered arm list
and the decision rule (the parts that must not drift after results
are seen)."""

import pytest

from src.sweep_v5 import PREREGISTRATION, check_decision_rule


def test_preregistered_arms_are_exactly_abcd():
    arms = {(a["arm"], a["rollout_steps_K"], a["rollout_weight"])
            for a in PREREGISTRATION["arms"]}
    assert arms == {("A", 4, 1.0), ("B", 8, 0.3),
                    ("C", 4, 0.3), ("D", 8, 0.1)}


def test_decision_rule_thresholds_are_the_declared_ones():
    rule = PREREGISTRATION["decision_rule"]
    assert rule["reversal_min"] == 0.80
    assert rule["mean_auc_min"] == 0.975
    assert rule["drift_h8_max"] == 0.65
    assert rule["drift_growth_max"] == 20.0


def test_decision_rule_passes_a_clear_winner():
    out = check_decision_rule({"mean_auc": 0.980, "reversal": 0.85},
                              {"h1": 0.030, "h8": 0.50})
    assert out["beats_both_endpoints"] is True
    assert out["drift_growth"] == pytest.approx(0.50 / 0.030)


def test_decision_rule_rejects_each_single_failure():
    good_sharp = {"mean_auc": 0.980, "reversal": 0.85}
    good_drift = {"h1": 0.030, "h8": 0.50}
    # v2-like: sharp but drifts (growth x44, h8 0.92)
    out = check_decision_rule(good_sharp, {"h1": 0.021, "h8": 0.922})
    assert not out["beats_both_endpoints"] and not out["checks"]["growth_ok"]
    # v4-like: steady but dull (reversal 0.62, AUC 0.966)
    out = check_decision_rule({"mean_auc": 0.966, "reversal": 0.62},
                              good_drift)
    assert not out["beats_both_endpoints"]
    assert not out["checks"]["reversal_ok"]
    assert not out["checks"]["mean_auc_ok"]
    # drift cut but growth too large (tiny h1 denominator)
    out = check_decision_rule(good_sharp, {"h1": 0.020, "h8": 0.60})
    assert not out["beats_both_endpoints"] and not out["checks"]["growth_ok"]
