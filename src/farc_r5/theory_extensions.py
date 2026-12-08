"""Sharpness, exact power, and predictive evidence planning for FAR-C."""
from __future__ import annotations

from dataclasses import dataclass

from scipy.stats import binom

from .planning import clopper_pearson_upper, maximum_allowable_failures


def sharp_selective_two_world(tau: float, alpha: float = 0.10) -> dict[str, float]:
    """Construct a three-output experiment attaining the sharp TV ceiling."""
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must lie in [0, 1]")
    if not 0.0 <= alpha < 0.5:
        raise ValueError("alpha must lie in [0, 0.5)")
    boundary = 1.0 - 2.0 * alpha
    retention = min(1.0, tau / boundary)
    if tau <= boundary:
        p_correct = retention * (1.0 - alpha)
        p_error = retention * alpha
        refusal = 1.0 - retention
        attained_error = alpha if retention > 0.0 else 0.0
    else:
        p_correct = (1.0 + tau) / 2.0
        p_error = (1.0 - tau) / 2.0
        refusal = 0.0
        attained_error = p_error
    bound = min(1.0, tau / boundary)
    return {
        "tv": tau,
        "alpha": alpha,
        "attained_conditional_error": attained_error,
        "retention": retention,
        "P_correct_mass": p_correct,
        "Q_correct_mass": p_correct,
        "P_error_mass": p_error,
        "Q_error_mass": p_error,
        "P_refusal_mass": refusal,
        "Q_refusal_mass": refusal,
        "bound": bound,
        "slack": bound - retention,
    }


def certification_power(
    accepted: int,
    true_risk: float,
    *,
    target_risk: float,
    delta: float,
) -> float:
    """Exact probability that a fixed policy receives a CP certificate."""
    if accepted < 0 or not 0.0 <= true_risk <= 1.0:
        raise ValueError("invalid accepted count or true risk")
    allowable = maximum_allowable_failures(accepted, target_risk, delta)
    if allowable is None:
        return 0.0
    return float(binom.cdf(allowable, accepted, true_risk))


def false_stop_probability(
    accepted: int,
    true_risk: float,
    *,
    target_risk: float,
    delta: float,
) -> float:
    return 1.0 - certification_power(
        accepted,
        true_risk,
        target_risk=target_risk,
        delta=delta,
    )


def predictive_followup_success_probability(
    failures: int,
    accepted: int,
    additional: int,
    design_risk: float,
    *,
    target_risk: float,
    delta: float,
) -> float:
    """Probability a follow-up sample crosses the certificate boundary."""
    if not 0.0 <= design_risk < target_risk < 1.0:
        raise ValueError("require 0 <= design_risk < target_risk < 1")
    if failures < 0 or accepted < failures or additional < 0:
        raise ValueError("invalid counts")
    final_n = accepted + additional
    maximum_total = maximum_allowable_failures(final_n, target_risk, delta)
    if maximum_total is None or maximum_total < failures:
        return 0.0
    return float(binom.cdf(maximum_total - failures, additional, design_risk))


@dataclass(frozen=True)
class PredictiveEvidencePlan:
    additional_units: int
    success_probability: float
    design_risk: float
    target_success_probability: float
    final_maximum_failures: int


def minimum_predictive_followup_units(
    failures: int,
    accepted: int,
    design_risk: float,
    *,
    target_risk: float,
    delta: float,
    beta: float = 0.20,
    maximum_search: int = 100_000,
) -> PredictiveEvidencePlan | None:
    """Smallest follow-up design with assurance at least ``1-beta``."""
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie in (0, 1)")
    target_probability = 1.0 - beta
    for additional in range(maximum_search + 1):
        probability = predictive_followup_success_probability(
            failures,
            accepted,
            additional,
            design_risk,
            target_risk=target_risk,
            delta=delta,
        )
        if probability >= target_probability:
            allowable = maximum_allowable_failures(
                accepted + additional, target_risk, delta
            )
            assert allowable is not None
            return PredictiveEvidencePlan(
                additional_units=additional,
                success_probability=probability,
                design_risk=design_risk,
                target_success_probability=target_probability,
                final_maximum_failures=allowable,
            )
    return None


def exact_false_authorization_probability(
    accepted: int,
    unsafe_risk: float,
    *,
    target_risk: float,
    delta: float,
) -> float:
    if unsafe_risk <= target_risk:
        raise ValueError("unsafe_risk must exceed target_risk")
    return certification_power(
        accepted,
        unsafe_risk,
        target_risk=target_risk,
        delta=delta,
    )


def observed_diagnosis(
    failures: int,
    accepted: int,
    *,
    target_risk: float,
    delta: float,
) -> str:
    """Return an evidence diagnosis without claiming a physical root cause."""
    if clopper_pearson_upper(0, accepted, delta) > target_risk:
        return "sample_size_impossibility"
    if clopper_pearson_upper(failures, accepted, delta) > target_risk:
        return "excess_error_evidence"
    return "certified"
