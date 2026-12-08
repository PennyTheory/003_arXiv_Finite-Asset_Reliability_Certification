import numpy as np
import pandas as pd

from farc_r5.rh20t_analysis import (
    _cluster_conformal_quantile,
    _condition_force,
    _episode_components,
    _summary,
)


def test_fixed_landmark_uses_common_visible_start_and_requires_rows():
    arrays = {
        "hf_timestamp_ms": np.arange(0, 5_000, 10),
        "joint_timestamp_ms": np.arange(500, 5_000, 20),
        "gripper_timestamp_ms": np.arange(300, 5_000, 20),
    }
    history_hf, future_hf, history_joint, history_gripper = _episode_components(arrays)
    assert arrays["hf_timestamp_ms"][history_hf][0] == 500
    assert arrays["hf_timestamp_ms"][future_hf][0] == 2_500
    assert history_hf.sum() == 200
    assert history_joint.sum() == 100
    assert history_gripper.sum() == 100


def test_channel_summary_and_degradation_are_deterministic():
    values = np.arange(120, dtype=float).reshape(20, 6)
    assert _summary(values).shape == (30,)
    scale = np.ones(6)
    first = _condition_force(values, "combined_degradation", scale, "episode")
    second = _condition_force(values, "combined_degradation", scale, "episode")
    assert np.array_equal(first, second)
    assert len(first) == 2
    assert _condition_force(values, "missing_force_channel", scale, "episode") is None


def test_task_cluster_conformal_uses_maximum_block_score_and_exact_rank():
    frame = pd.DataFrame(
        {
            "task_id": np.repeat([f"task_{i:02d}" for i in range(10)], 2),
            "task_user_block_id": [f"block_{i:02d}" for i in range(20)],
            "target": np.arange(20, dtype=float),
        }
    )
    prediction = frame["target"].to_numpy() - np.tile([0.1, 1.0], 10)
    quantile, tasks, rank = _cluster_conformal_quantile(
        frame, prediction, np.ones(20)
    )
    assert rank == 10
    assert quantile == 1.0
    assert np.allclose(tasks["task_max_scaled_residual"], 1.0)

