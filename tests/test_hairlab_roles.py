import csv
import hashlib

from farc_r5 import hairlab_roles
from farc_r5.hairlab_roles import ROLE_COUNTS, build_roles


def test_hairlab_roles_are_outcome_blind_and_deterministic(tmp_path, monkeypatch) -> None:
    census = tmp_path / "census.csv"
    with census.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "cohort",
                "cell_id",
                "eligible_100_cycle",
                "capacity_ratio",
            ),
        )
        writer.writeheader()
        for index in range(77):
            writer.writerow(
                {
                    "cohort": "hairlab",
                    "cell_id": f"cell-{index:03d}",
                    "eligible_100_cycle": "True",
                    "capacity_ratio": index / 100,
                }
            )
    monkeypatch.setattr(
        hairlab_roles,
        "CENSUS_SHA256",
        hashlib.sha256(census.read_bytes()).hexdigest(),
    )
    first = build_roles(census)
    second = build_roles(census)
    assert first == second
    assert len(first) == 77
    assert len({row["cell_id"] for row in first}) == 77
    assert {key: sum(row["role"] == key for row in first) for key in ROLE_COUNTS} == ROLE_COUNTS
