#!/usr/bin/env python3
"""Execute the frozen UConn RPT archive/source/schema audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from farc_r5.paths import repository_root
import re
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd


EXPECTED_HEADER = [
    "", "Week Number", "RPT Number", "Date (yyyy.mm.dd hh.mm.ss)",
    "Step Number", "State", "Time (s)", "Voltage (V)", "Current (A)",
    "Capacity (Ah)", "Segment Key", "Pulse Type", "Pulse SOC", "Life", "Num Cycles",
]
REQUIRED_NUMERIC = [
    "Unnamed: 0", "Week Number", "RPT Number", "Step Number", "Time (s)",
    "Voltage (V)", "Current (A)", "Capacity (Ah)",
]
OPTIONAL_NUMERIC = ["Pulse SOC"]
EXPECTED_HASHES = {
    "README.txt": "c5f28e56733ec8874e6e0dd35ffa65416fbfb56bdca7a16dd9739c6eab9fec9c",
    "LICENSE.txt": "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411",
    "CyclingParameters.csv": "15a42dbd5526348ed5d428638d156c6e0ba05764979e962d64996d47ec93a350",
    "rapid-soh-estimation-from-short-pulses-main.zip": "09e89c521b9d908d36cfe6544887db5ef6af8f00e1c7aa8de93804c10fa5d576",
    "rpt_data.zip": "11d9003536d61019573f2e2ccefc656c7bfc9acbe418758ca32b90913c219952",
    "cycling_part1.zip": "63546377f5f5b4bd9c3b4cd9b1dc112fbb2dceb7d80a04185ded51976e6d55c0",
    "cycling_part2.zip": "8d26d9fe47558b56a92fa982c0730c96572be438e19312f7961bdd452367601e",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--roles", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    issues: list[str] = []

    identity_checks = {}
    for name, expected in EXPECTED_HASHES.items():
        actual = sha256(source / name)
        identity_checks[name] = {"expected": expected, "actual": actual, "match": actual == expected}
        if actual != expected:
            issues.append(f"source hash mismatch: {name}")

    roles_obj = json.loads(args.roles.read_text(encoding="utf-8"))
    role_names = ("fit", "development", "policy_calibration", "locked_evaluation", "ood")
    role_by_cell: dict[str, str] = {}
    for role in role_names:
        for cell in roles_obj[role]:
            if cell in role_by_cell:
                issues.append(f"role overlap: cell {cell}")
            role_by_cell[cell] = role
    expected_cells = {f"{value:02d}" for value in range(2, 66)}
    if set(role_by_cell) != expected_cells:
        issues.append("role table does not equal cells 02-65")

    archive = source / "rpt_data.zip"
    member_rows: list[dict[str, object]] = []
    cell_members: dict[str, list[str]] = {cell: [] for cell in sorted(expected_cells)}
    total_rows = 0
    optional_missing = 0
    num_cycles_missing = 0
    unexpected_num_cycles_missing = 0
    header_variants: set[tuple[str, ...]] = set()
    try:
        with ZipFile(archive) as zip_file:
            names = sorted(name for name in zip_file.namelist() if name.lower().endswith(".csv"))
            if len(names) != 207:
                issues.append(f"expected 207 RPT members, found {len(names)}")
            if len(names) != len(set(names)):
                issues.append("duplicate archive member name")
            for member_index, name in enumerate(names, start=1):
                match = re.fullmatch(r"rpt_data/rpt_cell_(\d{2})_part(\d+)\.csv", name)
                if not match:
                    issues.append(f"unexpected member name: {name}")
                    continue
                cell, partition = match.group(1), int(match.group(2))
                if cell not in cell_members:
                    issues.append(f"unknown cell in member: {name}")
                    continue
                cell_members[cell].append(name)
                with zip_file.open(name) as raw:
                    header = raw.readline().decode("utf-8-sig").rstrip("\r\n").split(",")
                header_tuple = tuple(header)
                header_variants.add(header_tuple)
                header_ok = header == EXPECTED_HEADER
                if not header_ok:
                    issues.append(f"header mismatch: {name}")

                row_count = 0
                required_missing = 0
                member_num_cycles_missing = 0
                member_unexpected_num_cycles_missing = 0
                nonfinite = 0
                time_reversals = 0
                last_rpt: float | None = None
                last_time: float | None = None
                usecols = REQUIRED_NUMERIC + OPTIONAL_NUMERIC + ["Num Cycles"]
                with zip_file.open(name) as raw:
                    for chunk in pd.read_csv(raw, usecols=usecols, chunksize=200_000):
                        row_count += len(chunk)
                        required_missing += int(chunk[REQUIRED_NUMERIC].isna().sum().sum())
                        optional_missing += int(chunk[OPTIONAL_NUMERIC].isna().sum().sum())
                        missing_cycles = chunk["Num Cycles"].isna()
                        member_num_cycles_missing += int(missing_cycles.sum())
                        allowed_cycles_missing = (
                            (chunk["RPT Number"] == 42) & (chunk["Week Number"] == 21.0)
                        )
                        member_unexpected_num_cycles_missing += int(
                            (missing_cycles & ~allowed_cycles_missing).sum()
                        )
                        values = chunk[usecols].to_numpy(dtype=float, copy=False)
                        nonfinite += int(np.isinf(values).sum())
                        rpts = chunk["RPT Number"].to_numpy(dtype=float)
                        times = chunk["Time (s)"].to_numpy(dtype=float)
                        for rpt, time_value in zip(rpts, times, strict=True):
                            if last_rpt is not None:
                                if rpt < last_rpt or (rpt == last_rpt and time_value < float(last_time)):
                                    time_reversals += 1
                            last_rpt, last_time = rpt, time_value
                total_rows += row_count
                num_cycles_missing += member_num_cycles_missing
                unexpected_num_cycles_missing += member_unexpected_num_cycles_missing
                if required_missing:
                    issues.append(f"required numeric missingness in {name}: {required_missing}")
                if nonfinite:
                    issues.append(f"infinite numeric values in {name}: {nonfinite}")
                if member_unexpected_num_cycles_missing:
                    issues.append(
                        f"unexpected Num Cycles missingness in {name}: "
                        f"{member_unexpected_num_cycles_missing}"
                    )
                if time_reversals:
                    issues.append(f"RPT/time reversals in {name}: {time_reversals}")
                member_rows.append({
                    "member": name,
                    "cell_id": cell,
                    "role": role_by_cell.get(cell, "MISSING"),
                    "partition": partition,
                    "rows": row_count,
                    "header_ok": header_ok,
                    "required_numeric_missing": required_missing,
                    "num_cycles_missing": member_num_cycles_missing,
                    "unexpected_num_cycles_missing": member_unexpected_num_cycles_missing,
                    "infinite_numeric": nonfinite,
                    "rpt_time_reversals": time_reversals,
                })
                if member_index % 10 == 0:
                    print(f"audited {member_index}/{len(names)} members", flush=True)
    except (BadZipFile, OSError, UnicodeError, ValueError) as error:
        issues.append(f"archive scan failed: {type(error).__name__}: {error}")

    for cell, names in cell_members.items():
        if not names:
            issues.append(f"cell {cell} has no RPT member")
        partitions = sorted(int(re.search(r"part(\d+)\.csv$", name).group(1)) for name in names)
        if partitions != list(range(len(partitions))):
            issues.append(f"cell {cell} partition sequence is not contiguous from zero")

    with (output / "member_checks.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(member_rows[0]))
        writer.writeheader()
        writer.writerows(member_rows)

    summary = {
        "protocol_id": "FARC-R5-UCONN-SIGNAL-AUDIT-V1.1",
        "status": "VERIFIED_WITHIN_SCOPE" if not issues else "REFUTED",
        "physical_cells": len(cell_members),
        "member_count": len(member_rows),
        "total_rows": total_rows,
        "header_variant_count": len(header_variants),
        "optional_pulse_soc_missing_values": optional_missing,
        "num_cycles_missing_values": num_cycles_missing,
        "unexpected_num_cycles_missing_values": unexpected_num_cycles_missing,
        "role_cell_counts": {role: len(roles_obj[role]) for role in role_names},
        "role_member_counts": {
            role: sum(row["role"] == role for row in member_rows) for role in role_names
        },
        "source_identity_checks": identity_checks,
        "roles_sha256": sha256(args.roles),
        "issues": issues,
    }
    (output / "signal_audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
