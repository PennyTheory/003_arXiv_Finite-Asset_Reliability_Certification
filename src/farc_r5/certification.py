"""Finite-asset selective-risk certification with monotone quality control."""
from __future__ import annotations

from itertools import product
from math import ceil, log
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .planning import clopper_pearson_upper


def equal_simultaneous_delta(total_delta: float, group_count: int) -> float:
    """Bonferroni-safe one-sided error budget for each registered group."""
    if not 0 < total_delta < 1:
        raise ValueError("total_delta must lie strictly between zero and one")
    if isinstance(group_count, bool) or group_count < 1 or int(group_count) != group_count:
        raise ValueError("group_count must be a positive integer")
    return total_delta / int(group_count)


def minimum_zero_failure_units(
    target_risk: float = 0.10,
    total_delta: float = 0.05,
    group_count: int = 1,
) -> int:
    """Smallest independent-asset count that can pass with zero failures."""
    if not 0 < target_risk < 1:
        raise ValueError("target_risk must lie strictly between zero and one")
    delta_group = equal_simultaneous_delta(total_delta, group_count)
    candidate = max(1, ceil(log(delta_group) / log(1.0 - target_risk)))
    while clopper_pearson_upper(0, candidate, delta_group) > target_risk:
        candidate += 1
    while candidate > 1 and clopper_pearson_upper(0, candidate - 1, delta_group) <= target_risk:
        candidate -= 1
    return candidate


def selective_risk_frontier(
    failures: Sequence[bool | int],
    confidence: Sequence[float],
    *,
    target_risk: float = 0.10,
    delta: float = 0.05,
) -> pd.DataFrame:
    """Simultaneously evaluate every deployable threshold on independent assets.

    Equal confidence scores are retained or refused together. This prevents a
    calibration-only asset ordering from masquerading as a deployable rule.
    """
    errors = np.asarray(failures)
    scores = np.asarray(confidence, dtype=np.float64)
    if errors.ndim != 1 or scores.ndim != 1 or len(errors) != len(scores):
        raise ValueError("failures and confidence must be equal-length vectors")
    if len(errors) == 0:
        raise ValueError("at least one independent asset is required")
    if not np.isin(errors, (0, 1, False, True)).all():
        raise ValueError("failures must be binary")
    if not np.isfinite(scores).all():
        raise ValueError("confidence must be finite")
    if not 0 < target_risk < 1 or not 0 < delta < 1:
        raise ValueError("target_risk and delta must lie strictly between zero and one")

    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    ordered_errors = errors[order].astype(np.int64)
    cumulative = np.cumsum(ordered_errors)
    n = len(errors)
    threshold_ends = np.r_[ordered_scores[1:] < ordered_scores[:-1], True]
    threshold_count = int(threshold_ends.sum())
    threshold_delta = delta / threshold_count
    rows = []
    for index in range(n):
        accepted = index + 1
        threshold_end = bool(threshold_ends[index])
        upper = clopper_pearson_upper(
            int(cumulative[index]), accepted, threshold_delta
        )
        rows.append(
            {
                "accepted_units": accepted,
                "retention": accepted / n,
                "failures": int(cumulative[index]),
                "empirical_risk": float(cumulative[index] / accepted),
                "risk_upper": upper,
                "confidence_threshold": float(ordered_scores[index]),
                "deployable_threshold": bool(threshold_end),
                "certified": bool(threshold_end and upper <= target_risk),
                "selection_family_delta": delta,
                "threshold_count": threshold_count,
                "threshold_delta_bonferroni": threshold_delta,
            }
        )
    return pd.DataFrame(rows)


def maximum_safe_retention(
    failures: Sequence[bool | int],
    confidence: Sequence[float],
    *,
    target_risk: float = 0.10,
    delta: float = 0.05,
) -> dict[str, object]:
    """Return the largest threshold-defined retention with a valid certificate."""
    frontier = selective_risk_frontier(
        failures, confidence, target_risk=target_risk, delta=delta
    )
    passing = frontier.loc[frontier["certified"]]
    if passing.empty:
        return {
            "certified": False,
            "safe_retention": 0.0,
            "accepted_units": 0,
            "failures": 0,
            "risk_upper": None,
            "confidence_threshold": None,
            "threshold_count": int(frontier["threshold_count"].iloc[0]),
            "threshold_delta_bonferroni": float(
                frontier["threshold_delta_bonferroni"].iloc[0]
            ),
            "frontier": frontier,
        }
    selected = passing.loc[passing["accepted_units"].idxmax()]
    return {
        "certified": True,
        "safe_retention": float(selected["retention"]),
        "accepted_units": int(selected["accepted_units"]),
        "failures": int(selected["failures"]),
        "risk_upper": float(selected["risk_upper"]),
        "confidence_threshold": float(selected["confidence_threshold"]),
        "threshold_count": int(selected["threshold_count"]),
        "threshold_delta_bonferroni": float(
            selected["threshold_delta_bonferroni"]
        ),
        "frontier": frontier,
    }


def fixed_threshold_risk_frontier(
    failures: Sequence[bool | int],
    confidence: Sequence[float],
    thresholds: Sequence[float],
    *,
    target_risk: float = 0.10,
    delta: float = 0.05,
) -> pd.DataFrame:
    """Evaluate a threshold registry frozen before policy calibration.

    Unlike ``selective_risk_frontier``, this routine never derives candidate
    threshold values from calibration scores. This makes every tested policy
    fixed before its Bernoulli calibration sample is observed.
    """
    errors = np.asarray(failures)
    scores = np.asarray(confidence, dtype=np.float64)
    registry = np.asarray(thresholds, dtype=np.float64)
    if errors.ndim != 1 or scores.ndim != 1 or len(errors) != len(scores):
        raise ValueError("failures and confidence must be equal-length vectors")
    if len(errors) == 0:
        raise ValueError("at least one independent asset is required")
    if not np.isin(errors, (0, 1, False, True)).all():
        raise ValueError("failures must be binary")
    if not np.isfinite(scores).all():
        raise ValueError("confidence must be finite")
    if registry.ndim != 1 or len(registry) == 0 or not np.isfinite(registry).all():
        raise ValueError("thresholds must be a nonempty finite vector")
    if len(np.unique(registry)) != len(registry):
        raise ValueError("threshold registry must not contain duplicates")
    if not 0 < target_risk < 1 or not 0 < delta < 1:
        raise ValueError("target_risk and delta must lie strictly between zero and one")

    threshold_delta = delta / len(registry)
    rows = []
    for threshold in np.sort(registry):
        accepted_mask = scores >= threshold
        accepted = int(accepted_mask.sum())
        failure_count = int(errors[accepted_mask].astype(np.int64).sum())
        upper = clopper_pearson_upper(failure_count, accepted, threshold_delta)
        rows.append(
            {
                "accepted_units": accepted,
                "retention": accepted / len(errors),
                "failures": failure_count,
                "empirical_risk": failure_count / accepted if accepted else None,
                "risk_upper": upper,
                "confidence_threshold": float(threshold),
                "deployable_threshold": True,
                "certified": bool(upper <= target_risk),
                "selection_family_delta": delta,
                "threshold_count": len(registry),
                "threshold_delta_bonferroni": threshold_delta,
                "threshold_source": "precalibration_fixed_registry",
            }
        )
    return pd.DataFrame(rows)


def maximum_safe_retention_fixed_thresholds(
    failures: Sequence[bool | int],
    confidence: Sequence[float],
    thresholds: Sequence[float],
    *,
    target_risk: float = 0.10,
    delta: float = 0.05,
) -> dict[str, object]:
    """Return the largest certified policy in a fixed threshold registry."""
    frontier = fixed_threshold_risk_frontier(
        failures,
        confidence,
        thresholds,
        target_risk=target_risk,
        delta=delta,
    )
    passing = frontier.loc[frontier["certified"]]
    if passing.empty:
        return {
            "certified": False,
            "safe_retention": 0.0,
            "accepted_units": 0,
            "failures": 0,
            "risk_upper": None,
            "confidence_threshold": None,
            "threshold_count": len(thresholds),
            "threshold_delta_bonferroni": float(
                frontier["threshold_delta_bonferroni"].iloc[0]
            ),
            "frontier": frontier,
        }
    selected = passing.sort_values(
        ["accepted_units", "confidence_threshold"], ascending=[False, True]
    ).iloc[0]
    return {
        "certified": True,
        "safe_retention": float(selected["retention"]),
        "accepted_units": int(selected["accepted_units"]),
        "failures": int(selected["failures"]),
        "risk_upper": float(selected["risk_upper"]),
        "confidence_threshold": float(selected["confidence_threshold"]),
        "threshold_count": int(selected["threshold_count"]),
        "threshold_delta_bonferroni": float(
            selected["threshold_delta_bonferroni"]
        ),
        "frontier": frontier,
    }


def monotone_quality_envelope(
    cells: pd.DataFrame,
    quality_levels: Mapping[str, Sequence[object]],
    *,
    raw_column: str = "raw_safe_retention",
) -> pd.DataFrame:
    """Conservative lower envelope on a registered acquisition-quality lattice.

    Levels must be ordered from lowest to highest information. For quality q,
    the certified value is the minimum raw safe retention among all q' >= q.
    Therefore q1 <= q2 implies certified(q1) <= certified(q2), deterministically.
    """
    factors = list(quality_levels)
    if not factors or raw_column not in cells:
        raise ValueError("quality factors and raw retention are required")
    expected = list(product(*(quality_levels[factor] for factor in factors)))
    if len(cells) != len(expected) or cells.duplicated(factors).any():
        raise ValueError("cells must contain one row for every registered quality cell")
    observed = {tuple(row) for row in cells[factors].itertuples(index=False, name=None)}
    if observed != set(expected):
        raise ValueError("quality lattice is incomplete or contains unregistered levels")
    raw = cells[raw_column].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError("raw safe retention must lie in [0, 1]")

    ranks = {
        factor: {value: rank for rank, value in enumerate(levels)}
        for factor, levels in quality_levels.items()
    }
    output = cells.copy().reset_index(drop=True)
    envelopes = []
    limiting_cells = []
    for _, row in output.iterrows():
        dominates = np.ones(len(output), dtype=bool)
        for factor in factors:
            threshold_rank = ranks[factor][row[factor]]
            dominates &= output[factor].map(ranks[factor]).to_numpy() >= threshold_rank
        candidate_indices = np.flatnonzero(dominates)
        limiting_index = int(candidate_indices[np.argmin(raw[candidate_indices])])
        envelopes.append(float(raw[limiting_index]))
        limiting_cells.append("|".join(str(output.loc[limiting_index, factor]) for factor in factors))
    output["certified_safe_retention"] = envelopes
    output["limiting_higher_quality_cell"] = limiting_cells
    return output


def audit_envelope_monotonicity(
    enveloped: pd.DataFrame,
    quality_levels: Mapping[str, Sequence[object]],
    *,
    response: str = "certified_safe_retention",
    tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Audit every adjacent lattice edge, including all background contexts."""
    factors = list(quality_levels)
    indexed = enveloped.set_index(factors)[response]
    rows = []
    for factor, levels in quality_levels.items():
        for low, high in zip(levels, levels[1:]):
            others = [item for item in factors if item != factor]
            contexts = list(product(*(quality_levels[item] for item in others)))
            for context in contexts:
                low_key = dict(zip(others, context))
                high_key = dict(low_key)
                low_key[factor] = low
                high_key[factor] = high
                low_tuple = tuple(low_key[item] for item in factors)
                high_tuple = tuple(high_key[item] for item in factors)
                difference = float(indexed.loc[high_tuple] - indexed.loc[low_tuple])
                rows.append(
                    {
                        "factor": factor,
                        "low_level": low,
                        "high_level": high,
                        "context": "|".join(str(value) for value in context),
                        "difference": difference,
                        "violation": difference < -tolerance,
                    }
                )
    return pd.DataFrame(rows)


def activate_monotone_thresholds(
    cells: pd.DataFrame,
    quality_levels: Mapping[str, Sequence[object]],
    *,
    raw_column: str = "raw_safe_retention",
    envelope_column: str = "certified_safe_retention",
    tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Activate an upward-closed set of actual certified cell thresholds."""
    factors = list(quality_levels)
    output = cells.copy().reset_index(drop=True)
    if output.duplicated(factors).any():
        raise ValueError("quality cells must be unique")
    ranks = {
        factor: {value: rank for rank, value in enumerate(levels)}
        for factor, levels in quality_levels.items()
    }
    base_eligible = output[raw_column].gt(0) & np.isclose(
        output[raw_column], output[envelope_column], rtol=0.0, atol=tolerance
    )
    active = []
    for _, row in output.iterrows():
        dominates = np.ones(len(output), dtype=bool)
        for factor in factors:
            threshold_rank = ranks[factor][row[factor]]
            dominates &= output[factor].map(ranks[factor]).to_numpy() >= threshold_rank
        active.append(bool(base_eligible.loc[dominates].all()))
    output["policy_active"] = active
    output["operational_safe_retention"] = np.where(
        output["policy_active"], output[raw_column], 0.0
    )
    return output


def greatest_executable_monotone_policy(
    cells: pd.DataFrame,
    candidates: pd.DataFrame,
    quality_levels: Mapping[str, Sequence[object]],
    *,
    tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Return the greatest lattice-monotone policy backed by actual thresholds.

    ``candidates`` contains only already certified fixed-threshold policies and
    one zero-retention fallback for every cell. The finite iteration can only
    decrease a cell's candidate index, so it terminates. At the fixed point,
    every cell's deployed retention is no larger than every dominating cell's
    deployed retention and is attached to a threshold executable in that cell.
    Candidate-set inclusion also implies confidence-budget monotonicity: making
    certification stricter cannot increase the greatest feasible policy.
    """
    factors = list(quality_levels)
    required = {
        "cell_id",
        "retention",
        "confidence_threshold",
        "accepted_units",
        "failures",
        "risk_upper",
    }
    if not required.issubset(candidates.columns):
        raise ValueError("candidate table lacks executable-policy fields")
    output = cells.copy().reset_index(drop=True)
    if output.duplicated(factors).any() or output.cell_id.duplicated().any():
        raise ValueError("quality cells and cell IDs must be unique")
    ranks = {
        factor: {value: rank for rank, value in enumerate(levels)}
        for factor, levels in quality_levels.items()
    }
    options: dict[int, pd.DataFrame] = {}
    for cell_id in output.cell_id.astype(int):
        group = candidates.loc[candidates.cell_id.eq(cell_id)].copy()
        if group.empty or not np.isclose(group.retention, 0.0, atol=tolerance).any():
            raise ValueError(f"cell {cell_id} lacks a fallback candidate")
        group = group.sort_values(
            ["retention", "confidence_threshold"],
            ascending=[True, False],
            na_position="last",
        ).drop_duplicates("retention", keep="first")
        options[cell_id] = group.reset_index(drop=True)

    selected = {cell_id: len(group) - 1 for cell_id, group in options.items()}
    changed = True
    while changed:
        changed = False
        current = {
            cell_id: float(options[cell_id].loc[index, "retention"])
            for cell_id, index in selected.items()
        }
        for row in output.itertuples(index=False):
            dominates = np.ones(len(output), dtype=bool)
            for factor in factors:
                threshold_rank = ranks[factor][getattr(row, factor)]
                dominates &= (
                    output[factor].map(ranks[factor]).to_numpy() >= threshold_rank
                )
            upper = min(current[int(value)] for value in output.loc[dominates, "cell_id"])
            group = options[int(row.cell_id)]
            feasible = np.flatnonzero(group.retention.to_numpy() <= upper + tolerance)
            new_index = int(feasible[-1])
            if new_index < selected[int(row.cell_id)]:
                selected[int(row.cell_id)] = new_index
                changed = True

    selected_rows = []
    for cell_id in output.cell_id.astype(int):
        row = options[cell_id].loc[selected[cell_id]]
        selected_rows.append(
            {
                "cell_id": cell_id,
                "operational_safe_retention": float(row.retention),
                "operational_confidence_threshold": (
                    float(row.confidence_threshold)
                    if pd.notna(row.confidence_threshold)
                    else None
                ),
                "operational_accepted_units": int(row.accepted_units),
                "operational_accepted_failures": int(row.failures),
                "operational_risk_upper": (
                    float(row.risk_upper) if pd.notna(row.risk_upper) else None
                ),
            }
        )
    selected_frame = pd.DataFrame(selected_rows)
    output = output.merge(selected_frame, on="cell_id", how="left", validate="one_to_one")
    output["policy_active"] = output.operational_safe_retention.gt(0)
    return output
