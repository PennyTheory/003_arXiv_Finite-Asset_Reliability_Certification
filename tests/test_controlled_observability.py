from farc_r5.controlled_observability import run_controlled_observability


def test_tv_gate_stops_low_observability_and_allows_high_information():
    scenarios, units = run_controlled_observability()
    low = scenarios.set_index("scenario").loc["low_observability"]
    high = scenarios.set_index("scenario").loc["high_observability"]
    assert not bool(low.observability_passed)
    assert not bool(low.policy_active)
    assert low.primary_outcome == "observability_failure"
    assert bool(high.observability_passed)
    assert bool(high.risk_passed)
    assert bool(high.policy_active)
    assert high.operational_retention == 1.0
    assert set(units.role) == {"observability", "risk_calibration"}


def test_observability_roles_are_deterministic_and_disjoint():
    first_scenarios, first_units = run_controlled_observability()
    second_scenarios, second_units = run_controlled_observability()
    assert first_scenarios.equals(second_scenarios)
    assert first_units.equals(second_units)
    assert not first_units.duplicated(["scenario", "role", "world", "unit_id"]).any()
