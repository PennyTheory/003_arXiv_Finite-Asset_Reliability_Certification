"""Finite-sample observability and protocol-shift certificates."""
from __future__ import annotations

from math import ceil, exp, log, log1p, sqrt
from typing import Sequence

import numpy as np


def _log_multinomial_constant(categories: int) -> float:
    if isinstance(categories, bool) or int(categories) != categories or categories < 2:
        raise ValueError("categories must be an integer of at least two")
    categories = int(categories)
    value = categories * log(2.0)
    return value + log1p(-2.0 * exp(-value))


def multinomial_l1_radius(
    sample_count: int, categories: int, delta: float
) -> float:
    """Weissman et al. distribution-free L1 confidence radius."""
    if isinstance(sample_count, bool) or int(sample_count) != sample_count or sample_count < 1:
        raise ValueError("sample_count must be a positive integer")
    if not 0 < delta < 1:
        raise ValueError("delta must lie strictly between zero and one")
    log_constant = _log_multinomial_constant(categories)
    radius = sqrt(2.0 * (log_constant - log(delta)) / int(sample_count))
    return min(2.0, radius)


def coarsened_tv_interval(
    first_counts: Sequence[int],
    second_counts: Sequence[int],
    *,
    delta: float = 0.05,
) -> dict[str, float | int]:
    """Simultaneous TV interval for two frozen categorical representations."""
    first = np.asarray(first_counts)
    second = np.asarray(second_counts)
    if first.ndim != 1 or second.ndim != 1 or first.shape != second.shape:
        raise ValueError("count vectors must have the same one-dimensional shape")
    if len(first) < 2 or not 0 < delta < 1:
        raise ValueError("at least two categories and a valid delta are required")
    if (
        not np.issubdtype(first.dtype, np.integer)
        or not np.issubdtype(second.dtype, np.integer)
        or np.any(first < 0)
        or np.any(second < 0)
        or first.sum() < 1
        or second.sum() < 1
    ):
        raise ValueError("counts must be nonnegative integers with positive totals")
    first_n = int(first.sum())
    second_n = int(second.sum())
    empirical = 0.5 * float(
        np.abs(first / first_n - second / second_n).sum()
    )
    first_radius = multinomial_l1_radius(first_n, len(first), delta / 2.0)
    second_radius = multinomial_l1_radius(second_n, len(first), delta / 2.0)
    half_width = 0.5 * (first_radius + second_radius)
    return {
        "first_units": first_n,
        "second_units": second_n,
        "categories": len(first),
        "delta": delta,
        "empirical_tv": empirical,
        "tv_lower": max(0.0, empirical - half_width),
        "tv_upper": min(1.0, empirical + half_width),
        "tv_half_width": half_width,
    }


def minimum_equal_units_for_tv_half_width(
    target_half_width: float,
    categories: int,
    *,
    delta: float = 0.05,
) -> int:
    """Per-world unit count required for a declared two-sample TV precision."""
    if not 0 < target_half_width <= 1:
        raise ValueError("target_half_width must lie in (0, 1]")
    if not 0 < delta < 1:
        raise ValueError("delta must lie strictly between zero and one")
    log_constant = _log_multinomial_constant(categories)
    required = ceil(
        2.0 * (log_constant - log(delta / 2.0)) / target_half_width**2
    )
    while multinomial_l1_radius(required, categories, delta / 2.0) > target_half_width:
        required += 1
    return required


def two_world_retention_ceiling(tv_upper: float, target_risk: float) -> float:
    """Sharp common-retention ceiling for incompatible two-world actions."""
    if not 0 <= tv_upper <= 1 or not 0 <= target_risk < 0.5:
        raise ValueError("tv_upper must be in [0,1] and target_risk in [0,0.5)")
    return min(1.0, tv_upper / (1.0 - 2.0 * target_risk))


def shift_adjusted_cost_upper(
    calibration_cost_upper: float,
    cost_range: float,
    tv_shift_upper: float,
) -> float:
    """Upper deployment cost for a frozen policy under a TV shift bound."""
    if cost_range < 0 or not 0 <= tv_shift_upper <= 1:
        raise ValueError("cost_range must be nonnegative and TV must lie in [0,1]")
    return calibration_cost_upper + cost_range * tv_shift_upper


def shift_adjusted_regret_upper(
    calibration_regret_upper: float,
    cost_range: float,
    tv_shift_upper: float,
) -> float:
    """Deployment regret upper bound against a fixed comparator."""
    if cost_range < 0 or not 0 <= tv_shift_upper <= 1:
        raise ValueError("cost_range must be nonnegative and TV must lie in [0,1]")
    return calibration_regret_upper + 2.0 * cost_range * tv_shift_upper
