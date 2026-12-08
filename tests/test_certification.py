from itertools import product

import numpy as np
import pandas as pd
import pytest

from farc_r5.certification import (
    activate_monotone_thresholds,
    audit_envelope_monotonicity,
    equal_simultaneous_delta,
    fixed_threshold_risk_frontier,
    maximum_safe_retention,
    maximum_safe_retention_fixed_thresholds,
    minimum_zero_failure_units,
    monotone_quality_envelope,
    selective_risk_frontier,
)


def test_simultaneous_zero_failure_boundary_is_exact():
    assert equal_simultaneous_delta(0.05, 5) == pytest.approx(0.01)
    assert minimum_zero_failure_units(0.10, 0.05, 1) == 29
    assert minimum_zero_failure_units(0.10, 0.05, 5) == 44


def test_equal_scores_cannot_be_split_by_calibration_order():
    frontier = selective_risk_frontier([0] * 40, [1.0] * 20 + [0.5] * 20)
    assert frontier["deployable_threshold"].sum() == 2
    assert frontier["threshold_delta_bonferroni"].iloc[0] == pytest.approx(0.025)
    assert not frontier.loc[18, "deployable_threshold"]
    selected = maximum_safe_retention([0] * 40, [1.0] * 20 + [0.5] * 20)
    assert selected["certified"] is True
    assert selected["accepted_units"] == 40
    assert selected["threshold_count"] == 2


def test_no_finite_asset_certificate_returns_zero_retention():
    selected = maximum_safe_retention([0] * 7, list(range(7)))
    assert selected["certified"] is False
    assert selected["safe_retention"] == 0.0
    assert selected["risk_upper"] is None


def test_fixed_registry_does_not_derive_thresholds_from_calibration_scores():
    thresholds = [0.0, 0.5, 1.0]
    frontier = fixed_threshold_risk_frontier(
        [0] * 40, np.linspace(0.0, 2.0, 40), thresholds
    )
    assert frontier["confidence_threshold"].tolist() == thresholds
    assert frontier["threshold_count"].unique().tolist() == [3]
    assert set(frontier["threshold_source"]) == {"precalibration_fixed_registry"}
    selected = maximum_safe_retention_fixed_thresholds(
        [0] * 40, np.linspace(0.0, 2.0, 40), thresholds
    )
    assert selected["certified"] is True


def test_fixed_registry_rejects_duplicate_thresholds():
    with pytest.raises(ValueError, match="must not contain duplicates"):
        fixed_threshold_risk_frontier([0, 0], [0.1, 0.2], [0.0, 0.0])


def test_quality_envelope_removes_false_degradation_improvement():
    levels = {"sampling": (16, 64), "noise": (0.20, 0.05)}
    raw = {
        (16, 0.20): 0.90,
        (16, 0.05): 0.70,
        (64, 0.20): 0.60,
        (64, 0.05): 0.80,
    }
    cells = pd.DataFrame(
        [
            {"sampling": sampling, "noise": noise, "raw_safe_retention": raw[(sampling, noise)]}
            for sampling, noise in product(*levels.values())
        ]
    )
    result = monotone_quality_envelope(cells, levels)
    audit = audit_envelope_monotonicity(result, levels)
    assert audit["violation"].sum() == 0
    lowest = result.loc[result.sampling.eq(16) & result.noise.eq(0.20)].iloc[0]
    assert lowest.certified_safe_retention == pytest.approx(0.60)


def test_quality_lattice_must_be_complete():
    levels = {"sampling": (16, 64), "noise": (0.20, 0.05)}
    incomplete = pd.DataFrame(
        [{"sampling": 16, "noise": 0.20, "raw_safe_retention": 0.1}]
    )
    with pytest.raises(ValueError, match="every registered quality cell"):
        monotone_quality_envelope(incomplete, levels)


def test_executable_activation_is_upward_closed():
    levels = {"quality": (0, 1, 2)}
    cells = pd.DataFrame(
        {
            "quality": [0, 1, 2],
            "raw_safe_retention": [0.2, 0.3, 0.2],
            "certified_safe_retention": [0.2, 0.2, 0.2],
        }
    )
    result = activate_monotone_thresholds(cells, levels)
    assert result.policy_active.tolist() == [False, False, True]
    audit = audit_envelope_monotonicity(
        result, levels, response="operational_safe_retention"
    )
    assert audit.violation.sum() == 0
