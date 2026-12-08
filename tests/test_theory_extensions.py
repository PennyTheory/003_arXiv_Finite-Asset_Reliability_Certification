import numpy as np

from farc_r5.theory_extensions import (
    certification_power,
    minimum_predictive_followup_units,
    observed_diagnosis,
    predictive_followup_success_probability,
    sharp_selective_two_world,
)


def test_tv_bound_is_attained_for_fixed_risk_target() -> None:
    for alpha in (0.0, 0.1, 0.25, 0.49):
        for tau in np.linspace(0.0, 1.0, 21):
            result = sharp_selective_two_world(float(tau), alpha=alpha)
            assert abs(result["slack"]) < 1e-12
            assert result["P_correct_mass"] == result["Q_correct_mass"]
            assert result["P_error_mass"] == result["Q_error_mass"]
            assert result["attained_conditional_error"] <= alpha + 1e-12


def test_tv_construction_is_a_probability_distribution() -> None:
    for tau in np.linspace(0.0, 1.0, 21):
        result = sharp_selective_two_world(float(tau), alpha=0.1)
        assert abs(result["slack"]) < 1e-12
        np.testing.assert_allclose(
            result["P_correct_mass"] + result["P_error_mass"] + result["P_refusal_mass"],
            1.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            abs(result["P_correct_mass"] - result["P_error_mass"]),
            tau,
            atol=1e-12,
        )


def test_certification_power_separates_safe_and_unsafe_risk() -> None:
    safe = certification_power(200, 0.05, target_risk=0.20, delta=0.05)
    unsafe = certification_power(200, 0.25, target_risk=0.20, delta=0.05)
    assert safe > 0.99
    assert unsafe < 0.05


def test_predictive_plan_is_minimal() -> None:
    plan = minimum_predictive_followup_units(
        2, 20, 0.10, target_risk=0.20, delta=0.05, beta=0.20
    )
    assert plan is not None
    assert plan.success_probability >= 0.80
    if plan.additional_units:
        previous = predictive_followup_success_probability(
            2,
            20,
            plan.additional_units - 1,
            0.10,
            target_risk=0.20,
            delta=0.05,
        )
        assert previous < 0.80


def test_diagnosis_is_an_evidence_label() -> None:
    assert observed_diagnosis(0, 5, target_risk=0.20, delta=0.05) == "sample_size_impossibility"
    assert observed_diagnosis(6, 50, target_risk=0.20, delta=0.05) == "excess_error_evidence"
    assert observed_diagnosis(0, 20, target_risk=0.20, delta=0.05) == "certified"
