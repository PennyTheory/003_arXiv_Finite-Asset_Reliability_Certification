"""Certifiability frontiers and paired information-monotonicity audits."""
from __future__ import annotations

from itertools import product

import pandas as pd

from .planning import clopper_pearson_upper, maximum_allowable_failures


def binomial_certifiability_frontier(
    maximum_units: int,
    alpha: float = 0.10,
    delta: float = 0.05,
) -> pd.DataFrame:
    rows = []
    for accepted in range(1, maximum_units + 1):
        allowable = maximum_allowable_failures(accepted, alpha, delta)
        rows.append(
            {
                "accepted_units": accepted,
                "maximum_allowable_failures": allowable,
                "zero_failure_upper": clopper_pearson_upper(0, accepted, delta),
                "zero_failure_certifiable": allowable is not None,
            }
        )
    return pd.DataFrame(rows)


HIGH_INFORMATION = {
    "horizon": 128,
    "sampling_points": 64,
    "noise_sd": 0.05,
    "replications": 4,
    "dropout": 0.0,
    "shift": "matched",
}


def paired_monotonicity_audit(
    controlled: pd.DataFrame,
    response: str = "retention",
    tolerance: float = 1e-12,
) -> pd.DataFrame:
    factors = list(HIGH_INFORMATION)
    cell = controlled.groupby("cell_id", as_index=False).agg(
        **{response: (response, "mean")},
        **{factor: (factor, "first") for factor in factors},
    )
    rows = []
    for factor in factors:
        levels = list(pd.unique(cell[factor]))
        if len(levels) != 2:
            raise ValueError(f"factor {factor} must have exactly two levels")
        high = HIGH_INFORMATION[factor]
        low = next(level for level in levels if level != high)
        other = [candidate for candidate in factors if candidate != factor]
        low_values = cell.loc[cell[factor].eq(low)].set_index(other)[response]
        high_values = cell.loc[cell[factor].eq(high)].set_index(other)[response]
        if not low_values.index.equals(high_values.index):
            low_values, high_values = low_values.align(high_values, join="outer")
        if low_values.isna().any() or high_values.isna().any():
            raise ValueError("factorial pairing is incomplete")
        difference = high_values - low_values
        rows.append(
            {
                "factor": factor,
                "paired_comparisons": len(difference),
                "violations": int((difference < -tolerance).sum()),
                "ties": int((difference.abs() <= tolerance).sum()),
                "minimum_difference": float(difference.min()),
                "mean_difference": float(difference.mean()),
                "maximum_difference": float(difference.max()),
            }
        )
    return pd.DataFrame(rows)
