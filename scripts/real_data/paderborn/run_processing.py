#!/usr/bin/env python3
"""Build the frozen one-row-per-bearing feature product."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from farc_r5.paths import repository_root

import h5py
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


CHANNELS = ("phase_current_1", "phase_current_2", "vibration_1")
STATS = ("mean", "std", "rms", "ptp", "skew", "kurtosis")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summaries(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=0)),
        "rms": float(np.sqrt(np.mean(np.square(values)))),
        "ptp": float(np.ptp(values)),
        "skew": float(skew(values, bias=False)),
        "kurtosis": float(kurtosis(values, fisher=True, bias=False)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--roles", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    package = args.package.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "sealed").mkdir()

    roles = json.loads(args.roles.read_text(encoding="utf-8"))
    role_map = {
        bearing: role
        for role in ("development", "policy_calibration_external")
        for bearing in roles[role]
    }
    index = read_csv(package / "metadata/recording_index.csv")
    ontology = {row["bearing_id"]: row for row in read_csv(package / "metadata/bearing_ontology.csv")}
    conditions = sorted({row["condition"] for row in index})
    by_bearing: dict[str, list[dict[str, str]]] = {}
    for row in index:
        by_bearing.setdefault(row["bearing_id"], []).append(row)
    issues: list[str] = []
    rows: list[dict[str, object]] = []
    for bearing_index, bearing in enumerate(sorted(by_bearing), start=1):
        row_out: dict[str, object] = {
            "bearing_id": bearing,
            "role": role_map[bearing],
            "outcome_damaged": int(ontology[bearing]["cohort"] != "healthy"),
        }
        source_rows = by_bearing[bearing]
        for condition in conditions:
            condition_rows = [row for row in source_rows if row["condition"] == condition]
            if not condition_rows:
                issues.append(f"missing condition {bearing}/{condition}")
                continue
            per_recording: dict[str, list[float]] = {
                f"{channel}__{stat}": [] for channel in CHANNELS for stat in STATS
            }
            for metadata in condition_rows:
                with h5py.File(package / metadata["hdf5_shard"], "r") as handle:
                    group = handle[metadata["hdf5_group"]]["signals"]
                    for channel in CHANNELS:
                        stats = summaries(group[channel][...])
                        for stat, value in stats.items():
                            per_recording[f"{channel}__{stat}"].append(value)
            for key, values in per_recording.items():
                value = float(np.median(np.asarray(values, dtype=float)))
                if not np.isfinite(value):
                    issues.append(f"nonfinite feature {bearing}/{condition}/{key}")
                row_out[f"{condition}__{key}"] = value
        rows.append(row_out)
        print(f"processed {bearing_index}/32 bearings", flush=True)

    frame = pd.DataFrame(rows).sort_values("bearing_id").reset_index(drop=True)
    feature_columns = [column for column in frame if column not in {"bearing_id", "role", "outcome_damaged"}]
    if len(frame) != 32 or frame["bearing_id"].nunique() != 32:
        issues.append("bearing row contract")
    if len(feature_columns) != 72:
        issues.append(f"expected 72 features, found {len(feature_columns)}")
    if not np.isfinite(frame[feature_columns].to_numpy(dtype=float)).all():
        issues.append("nonfinite output matrix")

    development = frame.loc[frame["role"] == "development", ["bearing_id", *feature_columns, "outcome_damaged"]]
    calibration = frame.loc[frame["role"] == "policy_calibration_external"]
    calibration_inputs = calibration[["bearing_id", *feature_columns]]
    calibration_outcomes = calibration[["bearing_id", "outcome_damaged"]]
    development.to_csv(output / "development.csv", index=False)
    calibration_inputs.to_csv(output / "policy_calibration_inputs.csv", index=False)
    calibration_outcomes.to_csv(output / "sealed/policy_calibration_outcomes.csv", index=False)

    output_hashes = {
        path.relative_to(output).as_posix(): sha256(path)
        for path in sorted(output.rglob("*.csv"))
    }
    summary = {
        "protocol_id": "FARC-R5-PADERBORN-PROCESSING-V1",
        "status": "VERIFIED_WITHIN_SCOPE" if not issues else "REFUTED",
        "physical_bearing_rows": len(frame),
        "feature_columns": len(feature_columns),
        "role_rows": {"development": len(development), "policy_calibration_external": len(calibration)},
        "conditions": conditions,
        "channels": list(CHANNELS),
        "statistics": list(STATS),
        "issues": issues,
        "input_hashes": {
            "roles.json": sha256(args.roles),
            "recording_index.csv": sha256(package / "metadata/recording_index.csv"),
            "bearing_ontology.csv": sha256(package / "metadata/bearing_ontology.csv"),
            "package_manifest.csv": sha256(package / "metadata/package_manifest.csv"),
        },
        "output_hashes": output_hashes,
    }
    (output / "processing_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())

