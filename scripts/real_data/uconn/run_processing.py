#!/usr/bin/env python3
"""Build frozen early-RPT battery features with sealed downstream outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from farc_r5.paths import repository_root
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


VISIBLE_RPTS = (0, 1, 2)
TARGET_RPT = 10
REQUIRED_RPTS = set(VISIBLE_RPTS + (TARGET_RPT,))
USECOLS = [
    "RPT Number", "Step Number", "State", "Time (s)", "Voltage (V)",
    "Current (A)", "Capacity (Ah)", "Segment Key", "Pulse Type", "Pulse SOC", "Life",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pulse_dcir(frame: pd.DataFrame, pulse_type: str, soc: int) -> float:
    pulse = frame.loc[
        (frame["Segment Key"] == "slowpulse")
        & (frame["Pulse Type"] == pulse_type)
        & (frame["Pulse SOC"] == soc)
    ]
    steps = list(pulse["Step Number"].drop_duplicates())
    if len(steps) != 3:
        raise ValueError(f"expected three slow-pulse steps, found {steps}")
    pieces = []
    for step, length in zip(steps, (30, 10, 60), strict=True):
        segment = pulse.loc[pulse["Step Number"] == step].sort_values("Time (s)")
        time = segment["Time (s)"].to_numpy(dtype=float)
        voltage = segment["Voltage (V)"].to_numpy(dtype=float)
        time = time - time[0]
        unique_time, indices = np.unique(time, return_index=True)
        voltage = voltage[indices]
        if unique_time.size < 2:
            raise ValueError("pulse step has fewer than two unique times")
        grid = np.linspace(unique_time[0], unique_time[-1], length)
        pieces.append(PchipInterpolator(unique_time, voltage)(grid))
    pulse_voltage = np.hstack(pieces)
    if pulse_voltage.size != 100:
        raise AssertionError("interpolated pulse length")
    return abs(float((pulse_voltage[39] - pulse_voltage[29]) / (1.2 - 0.24)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--roles", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "sealed").mkdir()
    roles = json.loads(args.roles.read_text(encoding="utf-8"))
    role_names = ("fit", "development", "policy_calibration", "locked_evaluation", "ood")
    role_map = {cell: role for role in role_names for cell in roles[role]}
    issues: list[str] = []
    rows: list[dict[str, object]] = []

    with ZipFile(source / "rpt_data.zip") as archive:
        members = sorted(name for name in archive.namelist() if name.endswith(".csv"))
        members_by_cell: dict[str, list[str]] = {cell: [] for cell in role_map}
        for name in members:
            match = re.fullmatch(r"rpt_data/rpt_cell_(\d{2})_part(\d+)\.csv", name)
            if match and match.group(1) in members_by_cell:
                members_by_cell[match.group(1)].append(name)
        for cell_index, cell in enumerate(sorted(role_map), start=1):
            selected_chunks = []
            for name in members_by_cell[cell]:
                with archive.open(name) as handle:
                    for chunk in pd.read_csv(handle, usecols=USECOLS, chunksize=200_000):
                        chunk = chunk.loc[(chunk["Life"] == "1st") & chunk["RPT Number"].isin(REQUIRED_RPTS)]
                        if not chunk.empty:
                            selected_chunks.append(chunk)
            if not selected_chunks:
                issues.append(f"no selected RPT rows for cell {cell}")
                continue
            selected = pd.concat(selected_chunks, ignore_index=True)
            if set(selected["RPT Number"].unique()) != REQUIRED_RPTS:
                issues.append(f"required RPT set for cell {cell}: {sorted(selected['RPT Number'].unique())}")
                continue
            row: dict[str, object] = {"cell_id": cell, "role": role_map[cell]}
            capacities: dict[int, float] = {}
            dcirs: dict[tuple[int, str, int], float] = {}
            try:
                for rpt in sorted(REQUIRED_RPTS):
                    rpt_frame = selected.loc[selected["RPT Number"] == rpt]
                    discharge = rpt_frame.loc[rpt_frame["Segment Key"] == "ref_dchg"].sort_values("Time (s)")
                    if discharge.empty:
                        raise ValueError(f"missing ref_dchg at RPT {rpt}")
                    capacities[rpt] = float(discharge["Capacity (Ah)"].iloc[-1])
                    if rpt in VISIBLE_RPTS:
                        for pulse_type in ("chg", "dchg"):
                            for soc in (20, 50, 90):
                                dcirs[(rpt, pulse_type, soc)] = pulse_dcir(rpt_frame, pulse_type, soc)
            except (ValueError, IndexError) as error:
                issues.append(f"cell {cell}: {error}")
                continue
            for rpt in VISIBLE_RPTS:
                row[f"anchor_q_rpt{rpt}"] = capacities[rpt]
            row["anchor_delta_q_0_1"] = capacities[1] - capacities[0]
            row["anchor_delta_q_1_2"] = capacities[2] - capacities[1]
            row["anchor_q_slope_0_2"] = float(np.polyfit(np.asarray(VISIBLE_RPTS), np.asarray([capacities[r] for r in VISIBLE_RPTS]), 1)[0])
            for rpt in VISIBLE_RPTS:
                for pulse_type in ("chg", "dchg"):
                    for soc in (20, 50, 90):
                        row[f"enhanced_dcir_rpt{rpt}_{pulse_type}_{soc}"] = dcirs[(rpt, pulse_type, soc)]
            row["outcome_q_rpt10"] = capacities[TARGET_RPT]
            numeric = np.asarray([value for key, value in row.items() if key not in {"cell_id", "role"}], dtype=float)
            if not np.isfinite(numeric).all():
                issues.append(f"nonfinite cell product {cell}")
                continue
            rows.append(row)
            print(f"processed {cell_index}/64 cells", flush=True)

    frame = pd.DataFrame(rows).sort_values("cell_id").reset_index(drop=True)
    feature_columns = [column for column in frame if column.startswith("anchor_") or column.startswith("enhanced_")]
    if len(frame) != 64 or frame["cell_id"].nunique() != 64:
        issues.append(f"cell row contract: {len(frame)}")
    if len(feature_columns) != 24:
        issues.append(f"expected 24 features, found {len(feature_columns)}")

    role_counts = {}
    output_files: list[Path] = []
    for role in role_names:
        part = frame.loc[frame["role"] == role]
        role_counts[role] = len(part)
        if role in {"fit", "development"}:
            path = output / f"{role}.csv"
            part[["cell_id", *feature_columns, "outcome_q_rpt10"]].to_csv(path, index=False)
            output_files.append(path)
        else:
            input_path = output / f"{role}_inputs.csv"
            outcome_path = output / f"sealed/{role}_outcomes.csv"
            part[["cell_id", *feature_columns]].to_csv(input_path, index=False)
            part[["cell_id", "outcome_q_rpt10"]].to_csv(outcome_path, index=False)
            output_files.extend([input_path, outcome_path])
    expected_counts = {role: len(roles[role]) for role in role_names}
    if role_counts != expected_counts:
        issues.append(f"role counts {role_counts} != {expected_counts}")
    output_hashes = {path.relative_to(output).as_posix(): sha256(path) for path in output_files}
    summary = {
        "protocol_id": "FARC-R5-UCONN-PROCESSING-V1",
        "status": "VERIFIED_WITHIN_SCOPE" if not issues else "REFUTED",
        "physical_cell_rows": len(frame),
        "feature_columns": len(feature_columns),
        "anchor_feature_columns": sum(column.startswith("anchor_") for column in feature_columns),
        "enhanced_feature_columns": sum(column.startswith("enhanced_") for column in feature_columns),
        "visible_rpts": list(VISIBLE_RPTS),
        "target_rpt": TARGET_RPT,
        "role_rows": role_counts,
        "issues": issues,
        "input_hashes": {
            "rpt_data.zip": sha256(source / "rpt_data.zip"),
            "roles.json": sha256(args.roles),
            "official_code_archive": sha256(source / "rapid-soh-estimation-from-short-pulses-main.zip"),
        },
        "output_hashes": output_hashes,
        "sealed_outcomes_not_summarized": True,
    }
    (output / "processing_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())

