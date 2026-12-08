"""Generate exact theory tables and validate predictive plans."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .theory_extensions import (
    certification_power,
    exact_false_authorization_probability,
    minimum_predictive_followup_units,
    predictive_followup_success_probability,
    sharp_selective_two_world,
)


def write_theory_results(output: Path) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=False)
    sharpness = pd.DataFrame(
        [
            sharp_selective_two_world(float(tau), alpha=0.10)
            for tau in np.linspace(0.0, 1.0, 11)
        ]
    )
    power_rows = []
    for accepted in (10, 14, 20, 30, 50, 100, 200):
        for true_risk in (0.02, 0.05, 0.10, 0.15, 0.20, 0.22, 0.30):
            power = certification_power(
                accepted,
                true_risk,
                target_risk=0.20,
                delta=0.05,
            )
            power_rows.append(
                {
                    "accepted_units": accepted,
                    "true_risk": true_risk,
                    "certification_power": power,
                    "false_stop_probability": 1.0 - power,
                    "unsafe_false_authorization": (
                        exact_false_authorization_probability(
                            accepted,
                            true_risk,
                            target_risk=0.20,
                            delta=0.05,
                        )
                        if true_risk > 0.20
                        else None
                    ),
                }
            )
    power_table = pd.DataFrame(power_rows)

    planning_rows = []
    validation_seed = 943013
    rng = np.random.default_rng(validation_seed)
    for failures, accepted, design_risk in ((1, 20, 0.05), (2, 20, 0.10), (3, 30, 0.10)):
        plan = minimum_predictive_followup_units(
            failures,
            accepted,
            design_risk,
            target_risk=0.20,
            delta=0.05,
            beta=0.20,
        )
        assert plan is not None
        draws = rng.binomial(
            1, design_risk, size=(20_000, plan.additional_units)
        ).sum(axis=1)
        simulated = np.mean(draws <= plan.final_maximum_failures - failures)
        exact = predictive_followup_success_probability(
            failures,
            accepted,
            plan.additional_units,
            design_risk,
            target_risk=0.20,
            delta=0.05,
        )
        planning_rows.append(
            {
                "initial_failures": failures,
                "initial_accepted": accepted,
                "design_risk": design_risk,
                "additional_units": plan.additional_units,
                "final_maximum_failures": plan.final_maximum_failures,
                "exact_success_probability": exact,
                "simulated_success_probability": simulated,
                "absolute_validation_error": abs(exact - simulated),
            }
        )
    planning = pd.DataFrame(planning_rows)
    sharpness.to_csv(output / "tv_sharpness.csv", index=False)
    power_table.to_csv(output / "certification_power.csv", index=False)
    planning.to_csv(output / "predictive_planning_validation.csv", index=False)
    manifest = {
        "protocol_id": "FARC-R5-THEORY-EXPERIMENT-V3",
        "planning_validation_seed": validation_seed,
        "planning_validation_repetitions": 20_000,
        "maximum_sharpness_slack": float(sharpness.slack.abs().max()),
        "maximum_planning_validation_error": float(
            planning.absolute_validation_error.max()
        ),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest
