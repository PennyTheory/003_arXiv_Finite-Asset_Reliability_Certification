#!/usr/bin/env python3
"""Execute the immutable UConn physical-cell locked evaluation."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd
from scipy.stats import beta, binom


HERE = repository_root() / "configs"
PROTOCOL_PATH = HERE / "LOCKED_EVALUATION_PROTOCOL.json"



def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cp_upper(failures: int, trials: int, delta: float) -> float:
    return 1.0 if failures == trials else float(beta.ppf(1.0 - delta, failures + 1, trials - failures))


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return ranks


def exact_wilcoxon_two_sided(differences: np.ndarray) -> tuple[float, float, int]:
    nonzero = differences[differences != 0.0]
    if len(nonzero) == 0:
        return 0.0, 1.0, 0
    ranks = average_ranks(np.abs(nonzero))
    observed = float(ranks[nonzero > 0.0].sum())
    null_mean = float(ranks.sum() / 2.0)
    observed_distance = abs(observed - null_mean)
    extreme = 0
    total = 2 ** len(ranks)
    for signs in itertools.product((0, 1), repeat=len(ranks)):
        rank_sum = float(ranks[np.asarray(signs, dtype=bool)].sum())
        if abs(rank_sum - null_mean) + 1e-12 >= observed_distance:
            extreme += 1
    return observed, extreme / total, len(nonzero)


def self_test() -> None:
    statistic, pvalue, nonzero = exact_wilcoxon_two_sided(np.arange(1.0, 7.0))
    assert statistic == 21.0 and nonzero == 6 and abs(pvalue - 0.03125) < 1e-15
    statistic, pvalue, nonzero = exact_wilcoxon_two_sided(np.zeros(3))
    assert statistic == 0.0 and pvalue == 1.0 and nonzero == 0
    assert cp_upper(0, 15, 0.05) <= 0.20
    assert float(binom.cdf(0, 15, 0.20)) <= 0.05


def execute(prediction_path: Path, outcome_path: Path, calibration_summary_path: Path, output: Path) -> None:
    prediction_path = prediction_path.resolve()
    outcome_path = outcome_path.resolve()
    calibration_summary_path = calibration_summary_path.resolve()
    output = output.resolve()
    protocol = json.loads(PROTOCOL_PATH.read_text())
    if output.exists():
        raise FileExistsError(f"immutable formal output already exists: {output}")

    if protocol["protocol_id"] != "FARC-R5-UCONN-LOCKED-EVALUATION-V1":
        raise RuntimeError("unexpected protocol identity")
    calibration = json.loads(calibration_summary_path.read_text())
    if calibration["certificate_positive_gate"] is not True:
        raise RuntimeError("policy calibration did not pass the locked opening gate")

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
        if not np.isfinite(rows.select_dtypes(include=[np.number]).to_numpy(float)).all():
            raise RuntimeError("all predictions and outcomes must be finite")

        anchor = protocol["paired_comparator"]
        enhanced = protocol["certifiable_policy"]
        for name in (anchor, enhanced):
            prediction_col = f"{name}__prediction_q_rpt10"
            rows[f"{name}__absolute_error_ah"] = np.abs(rows[prediction_col] - rows.outcome_q_rpt10)
        tolerance = float(protocol["failure_tolerance_ah"])
        rows[f"{enhanced}__failure"] = (rows[f"{enhanced}__absolute_error_ah"] > tolerance).astype(int)
        failures = int(rows[f"{enhanced}__failure"].sum())
        trials = len(rows)
        pvalue = float(binom.cdf(failures, trials, protocol["target_failure_risk"]))
        upper = cp_upper(failures, trials, protocol["delta"])
        locked_certificate = bool(upper <= protocol["target_failure_risk"])

        differences = (
            rows[f"{anchor}__absolute_error_ah"].to_numpy(float)
            - rows[f"{enhanced}__absolute_error_ah"].to_numpy(float)
        )
        median_anchor = float(rows[f"{anchor}__absolute_error_ah"].median())
        median_enhanced = float(rows[f"{enhanced}__absolute_error_ah"].median())
        median_improvement = median_anchor - median_enhanced
        statistic, wilcoxon_pvalue, nonzero_pairs = exact_wilcoxon_two_sided(differences)
        incremental_value = bool(median_improvement >= 0.005 and wilcoxon_pvalue < 0.05)
        summary = {
            "status": "VERIFIED_WITHIN_SCOPE",
            "physical_cells": trials,
            "enhanced_failures": failures,
            "enhanced_empirical_failure_rate": failures / trials,
            "failure_tolerance_ah": tolerance,
            "exact_lower_tail_pvalue_at_target": pvalue,
            "enhanced_cp95_one_sided_upper": upper,
            "locked_certificate_positive_gate": locked_certificate,
            "anchor_median_absolute_error_ah": median_anchor,
            "enhanced_median_absolute_error_ah": median_enhanced,
            "median_absolute_error_improvement_ah": median_improvement,
            "wilcoxon_positive_rank_sum": statistic,
            "wilcoxon_nonzero_pairs": nonzero_pairs,
            "wilcoxon_two_sided_exact_pvalue": wilcoxon_pvalue,
            "incremental_value_positive_gate": incremental_value,
        }
        rows["role"] = role
        rows["failure_tolerance_ah"] = tolerance
        rows["acted"] = protocol["retention"] == 1.0
        error_columns = [column for column in rows if column.endswith("__absolute_error_ah")]
        rows[["cell_id", "role", *error_columns, f"{enhanced}__failure",
              "failure_tolerance_ah", "acted"]].to_csv(output / "locked_cell_results.csv", index=False)
        (output / "locked_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        generated = [output / "locked_cell_results.csv", output / "locked_summary.json"]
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
    parser.add_argument("--calibration-summary", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("self-test: VERIFIED_WITHIN_SCOPE")
        return
    if any(value is None for value in (args.predictions, args.outcomes, args.calibration_summary, args.output)):
        parser.error("--predictions, --outcomes, --calibration-summary, and --output are required")
    execute(args.predictions, args.outcomes, args.calibration_summary, args.output)


if __name__ == "__main__":
    main()

