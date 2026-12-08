"""Failure certificates and evidence-action recommendations."""
from __future__ import annotations

from dataclasses import dataclass

from .planning import BinomialCertificate, clopper_pearson_upper


FAILURE_ORDER = (
    "observability_failure",
    "sample_size_failure",
    "excess_error_evidence",
    "cost_failure",
)


@dataclass(frozen=True)
class DiagnosticInputs:
    accepted_units: int
    failures: int
    target_risk: float = 0.10
    delta: float = 0.05
    observability_passed: bool | None = None
    policy_cost: float | None = None
    comparator_cost: float | None = None


def diagnose(inputs: DiagnosticInputs) -> dict[str, object]:
    certificate = BinomialCertificate(
        inputs.failures,
        inputs.accepted_units,
        inputs.target_risk,
        inputs.delta,
    ).as_dict()
    zero_failure_upper = clopper_pearson_upper(
        0, inputs.accepted_units, inputs.delta
    )
    sample_size_failure = zero_failure_upper > inputs.target_risk
    excess_error_evidence = (
        not sample_size_failure
        and inputs.failures > 0
        and not certificate["certified"]
    )
    observability_failure = inputs.observability_passed is False
    cost_failure = (
        inputs.policy_cost is not None
        and inputs.comparator_cost is not None
        and inputs.policy_cost >= inputs.comparator_cost
    )
    flags = {
        "observability_failure": observability_failure,
        "sample_size_failure": sample_size_failure,
        "excess_error_evidence": excess_error_evidence,
        "cost_failure": cost_failure,
    }
    active = [name for name in FAILURE_ORDER if flags[name]]
    if not active and certificate["certified"]:
        primary = "certified"
    elif not active:
        primary = "uncertified_other"
    else:
        primary = active[0]

    recommendations: list[str] = []
    if observability_failure:
        recommendations.append(
            "improve deployment-visible sensing, horizon, or action compatibility before collecting calibration units"
        )
    if sample_size_failure:
        recommendations.append(
            "collect additional independent physical calibration units; repeated nested records do not count"
        )
    if excess_error_evidence:
        recommendations.append(
            "reduce accepted-unit errors using new fit/development data or lower retention; the finite sample does not identify a physical root cause"
        )
    if cost_failure:
        recommendations.append(
            "redesign and freeze the action registry, fallback, and cost mapping on development data"
        )
    return {
        **certificate,
        "zero_failure_upper_at_current_n": zero_failure_upper,
        "primary_diagnosis": primary,
        "active_failure_certificates": active,
        "failure_flags": flags,
        "recommendations": recommendations,
    }
