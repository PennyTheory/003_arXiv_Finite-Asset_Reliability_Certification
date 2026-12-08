"""Exact finite-asset certificate frontiers and evidence planning."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from scipy.optimize import brentq
from scipy.stats import beta


def _validate(failures: int, accepted: int, alpha: float, delta: float) -> None:
    if accepted < 0 or failures < 0 or failures > accepted:
        raise ValueError("require 0 <= failures <= accepted")
    if not 0 < alpha < 1 or not 0 < delta < 1:
        raise ValueError("alpha and delta must lie strictly between zero and one")


def clopper_pearson_upper(failures: int, accepted: int, delta: float = 0.05) -> float:
    if accepted == 0:
        return 1.0
    if failures < 0 or failures > accepted:
        raise ValueError("require 0 <= failures <= accepted")
    if not 0 < delta < 1:
        raise ValueError("delta must lie strictly between zero and one")
    if failures == accepted:
        return 1.0
    return float(beta.ppf(1.0 - delta, failures + 1, accepted - failures))


def certificate_deficit(
    failures: int, accepted: int, alpha: float = 0.10, delta: float = 0.05
) -> float:
    _validate(failures, accepted, alpha, delta)
    return max(0.0, clopper_pearson_upper(failures, accepted, delta) - alpha)


def minimum_certifiable_risk(failures: int, accepted: int, delta: float = 0.05) -> float:
    return clopper_pearson_upper(failures, accepted, delta)


def minimum_additional_zero_error_units(
    failures: int,
    accepted: int,
    alpha: float = 0.10,
    delta: float = 0.05,
    maximum_search: int = 1_000_000,
) -> int | None:
    _validate(failures, accepted, alpha, delta)
    if clopper_pearson_upper(failures, accepted, delta) <= alpha:
        return 0
    for additional in range(1, maximum_search + 1):
        if clopper_pearson_upper(failures, accepted + additional, delta) <= alpha:
            return additional
    return None


def maximum_allowable_failures(
    accepted: int, alpha: float = 0.10, delta: float = 0.05
) -> int | None:
    _validate(0, accepted, alpha, delta)
    passing = [
        failures
        for failures in range(accepted + 1)
        if clopper_pearson_upper(failures, accepted, delta) <= alpha
    ]
    return max(passing) if passing else None


def minimum_target_risk_for_observed_count(
    failures: int, accepted: int, delta: float = 0.05
) -> float:
    """Smallest alpha for which the observed count is certified."""
    return minimum_certifiable_risk(failures, accepted, delta)


@dataclass(frozen=True)
class BinomialCertificate:
    failures: int
    accepted: int
    target_risk: float = 0.10
    delta: float = 0.05

    def as_dict(self) -> dict[str, object]:
        _validate(self.failures, self.accepted, self.target_risk, self.delta)
        upper = clopper_pearson_upper(self.failures, self.accepted, self.delta)
        allowable = maximum_allowable_failures(
            self.accepted, self.target_risk, self.delta
        )
        additional = minimum_additional_zero_error_units(
            self.failures, self.accepted, self.target_risk, self.delta
        )
        return {
            "failures": self.failures,
            "accepted_units": self.accepted,
            "empirical_risk": self.failures / self.accepted if self.accepted else None,
            "risk_upper": upper,
            "target_risk": self.target_risk,
            "certificate_deficit": max(0.0, upper - self.target_risk),
            "certified": upper <= self.target_risk,
            "minimum_certifiable_risk": upper,
            "maximum_allowable_failures_at_current_n": allowable,
            "failure_reduction_required_at_current_n": (
                None if allowable is None else max(0, self.failures - allowable)
            ),
            "additional_zero_error_units_required": additional,
            "optimistic_final_accepted_units": (
                None if additional is None else self.accepted + additional
            ),
        }
