from farc_r5.controlled import (
    CONTROLLED_CONFIDENCE_THRESHOLDS,
    certify_factorial_fixed_registry,
    simulate_factorial_assets,
)


def test_controlled_factorial_has_registered_units_cells_and_edges():
    assets = simulate_factorial_assets(seed=7, unit_count=80)
    assert assets.cell_id.nunique() == 64
    assert assets.unit_id.nunique() == 80
    assert len(assets) == 64 * 80
    cells, audit = certify_factorial_fixed_registry(assets)
    assert len(cells) == 64
    assert len(audit) == 192
    assert audit.violation.sum() == 0
    assert (
        cells["operational_safe_retention"] <= cells["raw_safe_retention"] + 1e-12
    ).all()
    assert cells.loc[cells.policy_active, "operational_confidence_threshold"].notna().all()
    assert (cells.loc[~cells.policy_active, "operational_safe_retention"] == 0).all()


def test_controlled_factorial_is_deterministic():
    first = simulate_factorial_assets(seed=19, unit_count=12)
    second = simulate_factorial_assets(seed=19, unit_count=12)
    assert first.equals(second)


def test_r5_controlled_thresholds_are_fixed_and_monotone():
    assets = simulate_factorial_assets(seed=23, unit_count=140)
    cells, audit = certify_factorial_fixed_registry(assets)
    assert cells["threshold_count"].eq(len(CONTROLLED_CONFIDENCE_THRESHOLDS)).all()
    assert set(cells["threshold_source"]) == {"precalibration_fixed_registry"}
    assert audit["violation"].sum() == 0


def test_stricter_confidence_budget_cannot_increase_operational_retention():
    assets = simulate_factorial_assets(seed=29, unit_count=180)
    loose, _ = certify_factorial_fixed_registry(assets, family_delta=0.05)
    strict, _ = certify_factorial_fixed_registry(assets, family_delta=0.025)
    joined = loose[["cell_id", "operational_safe_retention"]].merge(
        strict[["cell_id", "operational_safe_retention"]],
        on="cell_id",
        suffixes=("_loose", "_strict"),
    )
    assert (
        joined.operational_safe_retention_strict
        <= joined.operational_safe_retention_loose + 1e-12
    ).all()
