"""Two-world controlled experiment in which the TV certificate gates action."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .observability import coarsened_tv_interval, two_world_retention_ceiling
from .planning import clopper_pearson_upper


SCENARIOS = {
    "low_observability": ((0.50, 0.50), (0.50, 0.50)),
    "high_observability": ((0.95, 0.05), (0.05, 0.95)),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_controlled_observability(
    *,
    observability_seed: int = 533013,
    risk_seed: int = 833013,
    observability_units_per_world: int = 2000,
    risk_units_per_world: int = 1000,
    target_risk: float = 0.10,
    requested_retention: float = 0.80,
    total_delta: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return scenario certificates and independent role-level observations."""
    if not 0 < requested_retention <= 1:
        raise ValueError("requested_retention must lie in (0, 1]")
    obs_rng = np.random.default_rng(observability_seed)
    risk_rng = np.random.default_rng(risk_seed)
    observability_delta = total_delta / 2 / len(SCENARIOS)
    risk_delta = total_delta / 2 / (len(SCENARIOS) * 2)
    scenario_rows = []
    unit_rows = []
    for scenario, (p_law, q_law) in SCENARIOS.items():
        counts = {}
        for world, probabilities in (("P", p_law), ("Q", q_law)):
            draw = obs_rng.choice(2, observability_units_per_world, p=probabilities)
            counts[world] = np.bincount(draw, minlength=2)
            for index, value in enumerate(draw):
                unit_rows.append(
                    {
                        "scenario": scenario,
                        "role": "observability",
                        "world": world,
                        "unit_id": f"obs_{scenario}_{world}_{index:04d}",
                        "category": int(value),
                        "failure": None,
                    }
                )
        tv = coarsened_tv_interval(
            counts["P"], counts["Q"], delta=observability_delta
        )
        ceiling = two_world_retention_ceiling(tv["tv_upper"], target_risk)
        observability_passed = requested_retention <= ceiling

        world_certified = []
        world_failures = []
        world_uppers = []
        for world, probabilities, correct_action in (
            ("P", p_law, 0),
            ("Q", q_law, 1),
        ):
            draw = risk_rng.choice(2, risk_units_per_world, p=probabilities)
            failure = draw != correct_action
            failures = int(failure.sum())
            upper = clopper_pearson_upper(
                failures, risk_units_per_world, risk_delta
            )
            world_failures.append(failures)
            world_uppers.append(upper)
            world_certified.append(upper <= target_risk)
            for index, (value, failed) in enumerate(zip(draw, failure)):
                unit_rows.append(
                    {
                        "scenario": scenario,
                        "role": "risk_calibration",
                        "world": world,
                        "unit_id": f"risk_{scenario}_{world}_{index:04d}",
                        "category": int(value),
                        "failure": int(failed),
                    }
                )
        policy_active = bool(observability_passed and all(world_certified))
        scenario_rows.append(
            {
                "scenario": scenario,
                "observability_units_per_world": observability_units_per_world,
                "empirical_tv": tv["empirical_tv"],
                "tv_lower": tv["tv_lower"],
                "tv_upper": tv["tv_upper"],
                "tv_delta": observability_delta,
                "target_risk": target_risk,
                "requested_retention": requested_retention,
                "retention_ceiling": ceiling,
                "observability_passed": observability_passed,
                "risk_units_per_world": risk_units_per_world,
                "P_failures": world_failures[0],
                "Q_failures": world_failures[1],
                "P_risk_upper": world_uppers[0],
                "Q_risk_upper": world_uppers[1],
                "risk_delta_per_world": risk_delta,
                "risk_passed": all(world_certified),
                "policy_active": policy_active,
                "operational_retention": 1.0 if policy_active else 0.0,
                "primary_outcome": (
                    "active"
                    if policy_active
                    else "observability_failure"
                    if not observability_passed
                    else "excess_error_evidence"
                ),
            }
        )
    return pd.DataFrame(scenario_rows), pd.DataFrame(unit_rows)


def write_controlled_observability_result(output: Path) -> dict[str, object]:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"immutable result already exists: {output}")
    output.mkdir(parents=True)
    scenarios, units = run_controlled_observability()
    scenario_path = output / "scenario_certificates.csv"
    unit_path = output / "independent_role_units.csv"
    scenarios.to_csv(scenario_path, index=False)
    units.to_csv(unit_path, index=False)
    manifest = {
        "protocol_id": "FARC-R5-CONTROLLED-OBSERVABILITY-V2",
        "observability_seed": 533013,
        "risk_seed": 833013,
        "observability_units_per_world": 2000,
        "risk_units_per_world": 1000,
        "target_risk": 0.10,
        "requested_retention": 0.80,
        "joint_total_delta": 0.05,
        "observability_family_delta": 0.025,
        "risk_family_delta": 0.025,
        "active_scenarios": int(scenarios["policy_active"].sum()),
        "observability_stops": int((~scenarios["observability_passed"]).sum()),
        "files": {
            scenario_path.name: _sha256(scenario_path),
            unit_path.name: _sha256(unit_path),
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest
