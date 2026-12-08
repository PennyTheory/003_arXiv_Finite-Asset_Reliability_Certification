import csv
from collections import Counter

from farc_r5.rh20t_roles import ROLE_COUNTS, build_task_roles


def test_cfg1_roles_are_task_grouped_and_outcome_blind(tmp_path):
    path = tmp_path / "episodes.csv"
    fields = ["numeric_valid", "task_id", "task_user_block_id"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for task_index in range(1, 125):
            task = f"task_{task_index:04d}"
            for user_index in range(2):
                writer.writerow(
                    {
                        "numeric_valid": "True",
                        "task_id": task,
                        "task_user_block_id": f"{task}-user_{user_index:04d}",
                    }
                )
    first = build_task_roles(path)
    second = build_task_roles(path)
    assert first == second
    assert {row["task_id"] for row in first}.isdisjoint(
        {"task_0001", "task_0002"}
    )
    assert Counter(row["role"] for row in first) == dict(ROLE_COUNTS)

