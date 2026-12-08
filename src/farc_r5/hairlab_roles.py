"""Outcome-blind physical-cell roles for the HAIRLAB experiment."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROLE_SALT = "FARC-R5-HAIRLAB-ROLES-V1"
ROLE_COUNTS = {
    "fit": 28,
    "interval_development": 14,
    "policy_calibration": 20,
    "locked_evaluation": 15,
}
CENSUS_SHA256 = "c06678cf47134bbd5e7f0eee3aa7873e4e62dfd617e87a0298630ea2e843a613"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_roles(census_path: Path) -> list[dict[str, str]]:
    if sha256_file(census_path) != CENSUS_SHA256:
        raise ValueError("cell census hash mismatch")
    with census_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    cells = sorted(
        row["cell_id"]
        for row in rows
        if row["cohort"] == "hairlab" and row["eligible_100_cycle"] == "True"
    )
    if len(cells) != sum(ROLE_COUNTS.values()) or len(cells) != len(set(cells)):
        raise ValueError("expected 77 unique eligible HAIRLAB cells")
    ordered = sorted(
        cells,
        key=lambda cell: hashlib.sha256(f"{ROLE_SALT}|{cell}".encode()).hexdigest(),
    )
    output: list[dict[str, str]] = []
    offset = 0
    for role, count in ROLE_COUNTS.items():
        for cell in ordered[offset : offset + count]:
            output.append(
                {
                    "cohort": "hairlab",
                    "cell_id": cell,
                    "role": role,
                    "assignment_hash": hashlib.sha256(
                        f"{ROLE_SALT}|{cell}".encode()
                    ).hexdigest(),
                }
            )
        offset += count
    return output


def write_roles(census_path: Path, roles_path: Path, manifest_path: Path) -> dict[str, object]:
    rows = build_roles(census_path)
    roles_path.parent.mkdir(parents=True, exist_ok=False)
    with roles_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "protocol_id": "FARC-R5-HAIRLAB-ROLES-V1",
        "assignment_inputs": ["cohort", "cell_id", "eligible_100_cycle"],
        "prohibited_assignment_inputs": [
            "capacity_ratio",
            "cycle_life",
            "waveform_features",
            "target",
        ],
        "role_counts": ROLE_COUNTS,
        "cell_count": len(rows),
        "census_sha256": CENSUS_SHA256,
        "roles_sha256": sha256_file(roles_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
