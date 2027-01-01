import pytest

from mlops_feature_registry_ab_experimentation.cli import main as cli_main, run_lifecycle, to_markdown
from mlops_feature_registry_ab_experimentation.drift import population_stability_index, psi_severity
from mlops_feature_registry_ab_experimentation.registry import ModelRegistry, StageTransitionError, dataset_fingerprint
from mlops_feature_registry_ab_experimentation.stats import (
    obrien_fleming_alpha,
    sample_ratio_mismatch,
    two_proportion_z_test,
)


def test_psi_identical_distributions_near_zero():
    ref = [float(i) for i in range(100)]
    psi = population_stability_index(ref, ref, bins=10)
    assert psi == pytest.approx(0.0, abs=1e-6)
    assert psi_severity(psi) == "stable"


def test_psi_severity_increases_with_shift():
    s_low = psi_severity(0.05)
    s_mid = psi_severity(0.15)
    s_high = psi_severity(0.30)
    assert s_low != s_high
    assert len({s_low, s_mid, s_high}) == 3


def test_dataset_fingerprint_deterministic():
    recs = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    assert dataset_fingerprint(recs) == dataset_fingerprint(recs)


def test_model_registry_invalid_stage_transition_rejected():
    reg = ModelRegistry()
    mv = reg.register(name="churn-v1", dataset_sha256="a" * 64, metrics={"auc": 0.88})
    with pytest.raises(StageTransitionError):
        reg.transition("churn-v1", mv.version, "production")


def test_srm_detects_severe_imbalance_and_passes_balanced():
    ok = sample_ratio_mismatch(control_n=5000, treatment_n=5020, expected_treatment_share=0.5)
    assert ok.mismatch is False
    bad = sample_ratio_mismatch(control_n=5000, treatment_n=4200, expected_treatment_share=0.5)
    assert bad.mismatch is True


def test_obrien_fleming_alpha_increases_toward_final_look():
    a1 = obrien_fleming_alpha(1, 3, alpha=0.05)
    a3 = obrien_fleming_alpha(3, 3, alpha=0.05)
    assert a1 < a3 <= 0.05


def test_two_proportion_z_test_detects_strong_lift():
    res = two_proportion_z_test(control_conversions=100, control_n=1000, treatment_conversions=160, treatment_n=1000)
    assert res.significant is True
    assert res.absolute_lift > 0


def test_cli_lifecycle_and_markdown(capsys):
    rep = run_lifecycle(seed=7)
    assert len(to_markdown(rep)) > 40
    rc = cli_main([])
    assert rc == 0
    assert len(capsys.readouterr().out.strip()) > 0
