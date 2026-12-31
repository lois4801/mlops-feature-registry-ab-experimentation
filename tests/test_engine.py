import math
import random

import pytest

from mlops_feature_registry_ab_experimentation.drift import (
    population_stability_index,
    promotion_decision,
    psi_severity,
    shadow_evaluate,
)
from mlops_feature_registry_ab_experimentation.stats import (
    chi_square_sf_df1,
    cuped_adjust,
    obrien_fleming_alpha,
    sample_ratio_mismatch,
    sequential_check,
    two_proportion_z_test,
)


def test_psi_detects_shift_and_is_near_zero_for_same_distribution():
    rng = random.Random(1)
    ref = [rng.gauss(0, 1) for _ in range(5000)]
    same = [rng.gauss(0, 1) for _ in range(5000)]
    shifted = [rng.gauss(1.0, 1.3) for _ in range(5000)]
    psi_same = population_stability_index(ref, same)
    psi_shift = population_stability_index(ref, shifted)
    assert psi_same < 0.05
    assert psi_shift > 0.25
    assert psi_severity(psi_same) == "stable" and psi_severity(psi_shift) == "significant_shift"
    assert psi_severity(0.15) == "moderate_shift"


def test_shadow_evaluation_and_promotion_decisions():
    labels = [1, 0, 1, 0, 1, 0]
    champ = [1, 0, 0, 0, 1, 1]
    chall = [1, 0, 1, 0, 1, 0]
    shadow = shadow_evaluate(labels, champ, chall)
    assert shadow.challenger_accuracy == 1.0 and shadow.champion_accuracy < 1.0
    assert promotion_decision({"f": 0.02}, shadow)["decision"] == "promote_challenger_to_canary"
    assert promotion_decision({"f": 0.4}, shadow)["decision"] == "hold_and_investigate_drift"
    with pytest.raises(ValueError):
        shadow_evaluate([], [], [])


def test_srm_chi_square():
    ok = sample_ratio_mismatch(5000, 5000)
    assert ok.chi_square == 0 and ok.p_value == 1.0 and not ok.mismatch
    bad = sample_ratio_mismatch(5400, 4600)
    assert bad.mismatch and bad.p_value < 0.001
    assert chi_square_sf_df1(3.8414588) == pytest.approx(0.05, abs=1e-6)


def test_two_proportion_z_test_and_confidence_interval():
    res = two_proportion_z_test(100, 1000, 140, 1000)
    assert res.absolute_lift == pytest.approx(0.04)
    assert res.ci_low < res.absolute_lift < res.ci_high
    assert res.significant and res.p_value < 0.01
    same = two_proportion_z_test(100, 1000, 100, 1000)
    assert same.z_statistic == 0 and same.p_value == pytest.approx(1.0) and not same.significant
    with pytest.raises(ValueError):
        two_proportion_z_test(5, 0, 1, 10)


def test_sequential_alpha_spending_is_conservative_early():
    bounds = [obrien_fleming_alpha(k, 4) for k in range(1, 5)]
    assert bounds == sorted(bounds)
    assert bounds[0] < 0.001 and bounds[-1] == pytest.approx(0.05)
    looks = [{"control_conversions": 50, "control_n": 1000, "treatment_conversions": 75, "treatment_n": 1000}] * 2
    result = sequential_check(looks, total_looks=4)
    assert len(result["looks"]) == 2
    with pytest.raises(ValueError):
        sequential_check(looks * 3, total_looks=4)


def test_cuped_reduces_variance():
    rng = random.Random(3)
    pre = [rng.gauss(0, 1) for _ in range(3000)]
    outcomes = [0.9 * x + rng.gauss(0, 0.5) for x in pre]
    result = cuped_adjust(outcomes, pre)
    assert result["theta"] == pytest.approx(0.9, abs=0.05)
    assert result["variance_reduction"] > 0.6
    assert math.isclose(sum(result["adjusted"]) / len(outcomes), sum(outcomes) / len(outcomes), abs_tol=1e-9)
