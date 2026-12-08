#!/usr/bin/env python3
"""Verify both UConn Table 7 certificates and the locked DCIR diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from farc_r5.paths import repository_root


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def lower_tail(k: int, n: int, probability: float) -> float:
    return math.fsum(
        math.comb(n, index) * probability**index * (1.0 - probability) ** (n - index)
        for index in range(k + 1)
    )


def cp_upper(k: int, n: int, delta: float) -> float:
    if k == n:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(200):
        midpoint = (low + high) / 2.0
        if lower_tail(k, n, midpoint) > delta:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2.0


def tied_rank_twice(values: list[float]) -> list[int]:
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks_twice = [0] * len(values)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        rank_twice = (start + 1) + stop
        for position in range(start, stop):
            ranks_twice[order[position]] = rank_twice
        start = stop
    return ranks_twice


def exact_wilcoxon_dynamic(differences: list[float]) -> tuple[float, float, int]:
    nonzero = [value for value in differences if value != 0.0]
    if not nonzero:
        return 0.0, 1.0, 0
    ranks_twice = tied_rank_twice([abs(value) for value in nonzero])
    observed_twice = sum(rank for rank, value in zip(ranks_twice, nonzero) if value > 0.0)
    total_rank_twice = sum(ranks_twice)
    distribution = Counter({0: 1})
    for rank in ranks_twice:
        updated = Counter(distribution)
        for subtotal, multiplicity in distribution.items():
            updated[subtotal + rank] += multiplicity
        distribution = updated
    observed_distance_twice = abs(2 * observed_twice - total_rank_twice)
    extreme = sum(
        multiplicity
        for rank_sum, multiplicity in distribution.items()
        if abs(2 * rank_sum - total_rank_twice) >= observed_distance_twice
    )
    return observed_twice / 2.0, extreme / (2 ** len(nonzero)), len(nonzero)


ROOT = repository_root()
CALIBRATION = ROOT / "results/real_data_v1/uconn_policy_calibration_v1_1"
LOCKED = ROOT / "results/real_data_v1/uconn_locked_evaluation_v1"
ANCHOR_ERROR = "anchor_capacity__absolute_error_ah"
ENHANCED_ERROR = "enhanced_capacity_dcir__absolute_error_ah"
FAILURE = "enhanced_capacity_dcir__failure"


def close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=5e-12), (actual, expected)


def verify_role(directory: Path, registry: dict, role: str) -> dict:
    locked = role == "locked_evaluation"
    stem = "locked" if locked else "calibration"
    row_file = "locked_cell_results.csv" if locked else "cell_results.csv"
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        assert sha256(directory / name) == digest, f"UConn digest mismatch: {name}"
    summary = json.loads((directory / f"{stem}_summary.json").read_text())
    rows = pd.read_csv(directory / row_file, dtype={"cell_id": str}, float_precision="round_trip")

    assert len(rows) == 15 and set(rows.cell_id) == set(registry[role])
    assert rows.role.eq(role).all() and rows.acted.eq(True).all()
    assert rows.failure_tolerance_ah.eq(0.06).all()
    errors = rows[[ANCHOR_ERROR, ENHANCED_ERROR]]
    assert np.isfinite(errors.to_numpy()).all() and errors.ge(0).all().all()
    failures = errors[ENHANCED_ERROR].gt(0.06)
    assert rows[FAILURE].eq(failures.astype(int)).all()
    failure_count = int(failures.sum())
    assert summary["physical_cells"] == len(rows)
    assert summary["enhanced_failures" if locked else "failures"] == failure_count == 0
    assert summary["failure_tolerance_ah"] == 0.06
    pvalue = lower_tail(failure_count, len(rows), 0.20)
    upper = cp_upper(failure_count, len(rows), 0.05)
    close(summary["exact_lower_tail_pvalue_at_target"], pvalue)
    close(summary["enhanced_cp95_one_sided_upper" if locked else "cp95_one_sided_upper"], upper)
    assert round(pvalue, 5) == 0.03518 and round(upper, 5) == 0.18104
    gate = "locked_certificate_positive_gate" if locked else "certificate_positive_gate"
    assert summary[gate] is (upper <= 0.20 and (locked or pvalue <= 0.05)) is True

    result = {"physical_cells": len(rows), "failures": failure_count, "exact_p": pvalue, "cp95_upper": upper}
    if locked:
        anchor, enhanced = errors[ANCHOR_ERROR], errors[ENHANCED_ERROR]
        improvement = float(anchor.median() - enhanced.median())
        statistic, wilcoxon_pvalue, nonzero = exact_wilcoxon_dynamic((anchor - enhanced).tolist())
        close(summary["anchor_median_absolute_error_ah"], anchor.median())
        close(summary["enhanced_median_absolute_error_ah"], enhanced.median())
        close(summary["median_absolute_error_improvement_ah"], improvement)
        close(summary["wilcoxon_positive_rank_sum"], statistic)
        close(summary["wilcoxon_two_sided_exact_pvalue"], wilcoxon_pvalue)
        assert summary["wilcoxon_nonzero_pairs"] == nonzero
        assert summary["incremental_value_positive_gate"] is (improvement >= 0.005 and wilcoxon_pvalue < 0.05)
        result["diagnostic_wilcoxon_p"] = wilcoxon_pvalue
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=CALIBRATION)
    parser.add_argument("--locked", type=Path, default=LOCKED)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    registry = json.loads((ROOT / "configs/uconn_roles.json").read_text())
    assert set(registry["policy_calibration"]).isdisjoint(registry["locked_evaluation"])
    result = {
        "status": "PASS",
        "policy_calibration": verify_role(args.calibration, registry, "policy_calibration"),
        "locked_evaluation": verify_role(args.locked, registry, "locked_evaluation"),
    }
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
