import pandas as pd
import pytest

from farc_r5.rh20t_planning import rh20t_width_plans


def test_zero_retention_is_width_failure_before_sample_collection():
    blocks = pd.DataFrame(
        {
            "condition": ["nominal"] * 32,
            "task_id": [f"task_{index:02d}" for index in range(32)],
            "prediction": [0.6] * 32,
            "interval_half_width": [0.5] * 32,
        }
    )
    certificates = pd.DataFrame(
        {
            "condition": ["nominal"],
            "sensor_state": ["sensor_state_ok"],
            "policy_active": [False],
            "raw_retained_tasks": [0],
            "accepted_units": [0],
            "additional_zero_error_units_required": [14],
        }
    )
    plan = rh20t_width_plans(blocks, certificates, 1.0).iloc[0]
    assert plan["primary_planning_diagnosis"] == "operational_width_failure"
    assert not plan["additional_task_plan_immediately_actionable"]
    assert plan["required_width_reduction_fraction_optimistic"] == pytest.approx(0.2)
