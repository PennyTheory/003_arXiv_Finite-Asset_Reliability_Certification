"""Independent controlled cost evaluation of registered FAR-C policies."""
from __future__ import annotations

import hashlib
import json
from math import log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from .controlled import (
    QUALITY_LEVELS,
    certify_factorial_fixed_registry,
    simulate_factorial_assets,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controlled_cost_evaluation(
    *,
    calibration_seed: int = 523013,
    evaluation_seed: int = 823013,
    calibration_units: int = 256,
    evaluation_units: int = 1000,
    total_delta: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate fixed-registry policies on independent controlled units."""
    risk_family_delta = total_delta / 2.0
    cost_family_delta = total_delta / 2.0
    calibration = simulate_factorial_assets(calibration_seed, calibration_units)
    policies, _ = certify_factorial_fixed_registry(
        calibration, family_delta=risk_family_delta
    )
    evaluation = simulate_factorial_assets(evaluation_seed, evaluation_units)
    delta_cell = cost_family_delta / len(policies)
    difference_width = 11.0
    asset_rows = []
    cell_rows = []
    for _, policy in policies.iterrows():
        cell_id = int(policy["cell_id"])
        group = evaluation.loc[evaluation["cell_id"].eq(cell_id)].copy()
        active = bool(policy["policy_active"])
        threshold = policy["operational_confidence_threshold"] if active else np.inf
        accepted = group["confidence"].to_numpy() >= threshold
        predicted_action = np.where(group["score"].to_numpy() >= 0, 1, -1)
        action = np.where(accepted, predicted_action, 1)
        state = group["label"].to_numpy()
        policy_cost = np.where(
            state == -1,
            np.where(action == -1, 0.0, 2.0),
            np.where(action == 1, 1.0, 10.0),
        )
        comparator_cost = np.where(state == -1, 2.0, 1.0)
        regret = policy_cost - comparator_cost
        mean_regret = float(regret.mean())
        regret_radius = difference_width * sqrt(
            log(1.0 / delta_cell) / (2 * len(group))
        )
        regret_upper = mean_regret + regret_radius
        accepted_count = int(accepted.sum())
        accepted_failures = int((accepted & (predicted_action != state)).sum())
        cell_rows.append(
            {
                "cell_id": cell_id,
                **{factor: policy[factor] for factor in QUALITY_LEVELS},
                "policy_active": active,
                "calibration_confidence_threshold": (
                    float(threshold) if np.isfinite(threshold) else None
                ),
                "threshold_source": "precalibration_fixed_registry",
                "evaluation_units": len(group),
                "evaluation_accepted_units": accepted_count,
                "evaluation_retention": accepted_count / len(group),
                "evaluation_accepted_failures": accepted_failures,
                "evaluation_selective_risk": (
                    accepted_failures / accepted_count if accepted_count else None
                ),
                "policy_mean_cost": float(policy_cost.mean()),
                "comparator_mean_cost": float(comparator_cost.mean()),
                "paired_mean_regret": mean_regret,
                "regret_upper_hoeffding": regret_upper,
                "cost_benefit_certified": regret_upper < 0,
                "cell_delta_bonferroni": delta_cell,
            }
        )
        for position, (_, unit) in enumerate(group.iterrows()):
            asset_rows.append(
                {
                    "cell_id": cell_id,
                    "unit_id": unit["unit_id"],
                    "state": int(state[position]),
                    "accepted": bool(accepted[position]),
                    "action": int(action[position]),
                    "policy_cost": float(policy_cost[position]),
                    "comparator_cost": float(comparator_cost[position]),
                    "paired_regret": float(regret[position]),
                }
            )
    return pd.DataFrame(cell_rows), pd.DataFrame(asset_rows)


def write_controlled_cost_result(output: Path) -> dict[str, object]:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"immutable result already exists: {output}")
    output.mkdir(parents=True)
    cells, assets = controlled_cost_evaluation()
    cell_path = output / "cell_cost_certificates.csv"
    asset_path = output / "paired_evaluation_costs.csv"
    cells.to_csv(cell_path, index=False)
    assets.to_csv(asset_path, index=False)
    manifest = {
        "protocol_id": "FARC-R5-CONTROLLED-COST-V2",
        "threshold_source": "precalibration_fixed_registry",
        "calibration_seed": 523013,
        "evaluation_seed": 823013,
        "calibration_units_per_cell": 256,
        "evaluation_units_per_cell": 1000,
        "joint_total_delta": 0.05,
        "risk_family_delta": 0.025,
        "cost_family_delta": 0.025,
        "registered_cell_count": len(cells),
        "active_policy_cells": int(cells["policy_active"].sum()),
        "cost_benefit_authorized_cells": int(cells["cost_benefit_certified"].sum()),
        "all_refusal_cells": int((cells["evaluation_accepted_units"] == 0).sum()),
        "files": {path.name: _sha256(path) for path in (cell_path, asset_path)},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest
