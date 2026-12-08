import pytest

from farc_r5.observability import (
    coarsened_tv_interval,
    minimum_equal_units_for_tv_half_width,
    multinomial_l1_radius,
    shift_adjusted_cost_upper,
    shift_adjusted_regret_upper,
    two_world_retention_ceiling,
)


def test_coarsened_tv_interval_contains_empirical_value():
    result = coarsened_tv_interval([90, 10], [50, 50])
    assert result["empirical_tv"] == pytest.approx(0.4)
    assert result["tv_lower"] <= 0.4 <= result["tv_upper"]
    assert result["tv_upper"] <= 1.0


def test_tv_precision_planner_matches_radius():
    required = minimum_equal_units_for_tv_half_width(0.2, 4)
    assert multinomial_l1_radius(required, 4, 0.025) <= 0.2
    assert multinomial_l1_radius(required - 1, 4, 0.025) > 0.2


def test_two_world_ceiling_and_shift_bounds():
    assert two_world_retention_ceiling(0.0, 0.0) == pytest.approx(0.0)
    assert two_world_retention_ceiling(0.08, 0.1) == pytest.approx(0.1)
    assert two_world_retention_ceiling(0.8, 0.1) == pytest.approx(1.0)
    assert shift_adjusted_cost_upper(0.2, 4.0, 0.05) == pytest.approx(0.4)
    assert shift_adjusted_regret_upper(0.1, 4.0, 0.05) == pytest.approx(0.5)


def test_invalid_count_vectors_fail_closed():
    with pytest.raises(ValueError):
        coarsened_tv_interval([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        two_world_retention_ceiling(0.5, 0.5)
