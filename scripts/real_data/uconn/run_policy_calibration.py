#!/usr/bin/env python3
"""Execute the immutable UConn physical-cell policy calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd
from scipy.stats import beta, binom


HERE = repository_root() / "configs"
PROTOCOL_PATH = HERE / "POLICY_CALIBRATION_PROTOCOL.json"



def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cp_upper(failures: int, trials: int, delta: float) -> float:
    return 1.0 if failures == trials else float(beta.ppf(1.0 - delta, failures + 1, trials - failures))


def self_test() -> None:
    assert abs(float(binom.cdf(0, 15, 0.20)) - 0.8**15) < 1e-15
    assert cp_upper(0, 15, 0.05) <= 0.20
    assert cp_upper(1, 15, 0.05) > 0.20


def execute(prediction_path: Path, outcome_path: Path, output: Path) -> None:
    prediction_path = prediction_path.resolve()
    outcome_path = outcome_path.resolve()
    output = output.resolve()
    protocol = json.loads(PROTOCOL_PATH.read_text())
    if output.exists():
        raise FileExistsError(f"immutable formal output already exists: {output}")

    if protocol["protocol_id"] != "FARC-R5-UCONN-POLICY-CALIBRATION-V1.1":
        raise RuntimeError("unexpected protocol identity")

    role = protocol["role"]
    registry = json.loads((HERE / "uconn_roles.json").read_text())
    registered_cells = set(registry[role])
    expected_units = protocol["expected_units"]
    output.mkdir(parents=True)
    try:
        predictions = pd.read_csv(prediction_path, dtype={"cell_id": str})
        outcomes = pd.read_csv(outcome_path, dtype={"cell_id": str})
        if len(predictions) != expected_units or len(outcomes) != expected_units:
            raise RuntimeError("expected exactly 15 prediction and outcome rows")
        if set(predictions.cell_id) != registered_cells or set(outcomes.cell_id) != registered_cells:
            raise RuntimeError(f"prediction and outcome IDs must match the frozen {role} role")
        rows = predictions.merge(outcomes, on="cell_id", how="inner", validate="one_to_one")
        numeric = rows.select_dtypes(include=[np.number]).to_numpy(float)
        if not np.isfinite(numeric).all():
            raise RuntimeError("all predictions and outcomes must be finite")

        tolerance = float(protocol["failure_tolerance_ah"])
        for name in (protocol["descriptive_comparator"], protocol["certifiable_policy"]):
            prediction_col = f"{name}__prediction_q_rpt10"
            rows[f"{name}__absolute_error_ah"] = np.abs(rows[prediction_col] - rows.outcome_q_rpt10)
        enhanced = protocol["certifiable_policy"]
        rows[f"{enhanced}__failure"] = (rows[f"{enhanced}__absolute_error_ah"] > tolerance).astype(int)
        failures = int(rows[f"{enhanced}__failure"].sum())
        trials = len(rows)
        pvalue = float(binom.cdf(failures, trials, protocol["target_failure_risk"]))
        upper = cp_upper(failures, trials, protocol["delta"])
        certificate_gate = bool(pvalue <= protocol["delta"] and upper <= protocol["target_failure_risk"])
        summary = {
            "policy": enhanced,
            "physical_cells": trials,
            "failures": failures,
            "empirical_failure_rate": failures / trials,
            "failure_tolerance_ah": tolerance,
            "exact_lower_tail_pvalue_at_target": pvalue,
            "cp95_one_sided_upper": upper,
            "certificate_positive_gate": certificate_gate,
            "procedural_limitation": protocol["procedural_limitation"],
        }
        rows["role"] = role
        rows["failure_tolerance_ah"] = tolerance
        rows["acted"] = protocol["retention"] == 1.0
        error_columns = [column for column in rows if column.endswith("__absolute_error_ah")]
        rows[["cell_id", "role", *error_columns, f"{enhanced}__failure",
              "failure_tolerance_ah", "acted"]].to_csv(output / "cell_results.csv", index=False)
        (output / "calibration_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        generated = [output / "cell_results.csv", output / "calibration_summary.json"]
        manifest = {
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "runner_sha256": sha256(Path(__file__)),
            "input_sha256": {"predictions": sha256(prediction_path), "outcomes": sha256(outcome_path)},
            "files": {path.name: sha256(path) for path in generated},
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    except Exception as exc:
        (output / "FAILED_RUN.json").write_text(json.dumps({"error_type": type(exc).__name__, "error": str(exc)}, indent=2) + "\n")
        raise
    print(json.dumps({"manifest": manifest, "summary": summary}, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--outcomes", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("self-test: VERIFIED_WITHIN_SCOPE")
        return
    if args.predictions is None or args.outcomes is None or args.output is None:
        parser.error("--predictions, --outcomes, and --output are required")
    execute(args.predictions, args.outcomes, args.output)


if __name__ == "__main__":
    main()
