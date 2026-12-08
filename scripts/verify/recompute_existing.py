#!/usr/bin/env python3
"""Independently audit the packaged aggregate and per-unit FAR-C results."""
from __future__ import annotations

import argparse
import hashlib
import json
from math import log, log1p, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

from farc_r5.paths import repository_root


ROOT = repository_root()
OUTPUT = ROOT / "outputs" / "independent_existing"
ATOL = 5e-12
MC_ATOL = 0.01


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual: float, expected: float, label: str) -> None:
    if not np.isclose(actual, expected, rtol=0.0, atol=ATOL, equal_nan=True):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def cp_upper(failures: int, accepted: int, delta: float) -> float:
    if accepted == 0 or failures == accepted:
        return 1.0
    return float(beta.ppf(1.0 - delta, failures + 1, accepted - failures))


def allowable_failures(accepted: int, alpha: float, delta: float) -> int | None:
    allowed = [
        failures
        for failures in range(accepted + 1)
        if cp_upper(failures, accepted, delta) <= alpha
    ]
    return max(allowed) if allowed else None


def record(checks: list[dict[str, Any]], check_id: str, method: str, details: Any) -> None:
    checks.append(
        {
            "id": check_id,
            "status": "VERIFIED_WITHIN_SCOPE",
            "method": method,
            "details": details,
        }
    )


def verify_hashes(checks: list[dict[str, Any]]) -> None:
    packaged = 0
    omitted = 0
    for manifest_path in sorted((ROOT / "results").rglob("manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        distributed = manifest.get("files", {})
        not_distributed = manifest.get("not_distributed", {})
        if set(distributed) & set(not_distributed):
            raise AssertionError(f"ambiguous result distribution: {manifest_path}")
        omitted += len(not_distributed)
        for filename, expected in distributed.items():
            path = manifest_path.parent / filename
            if not path.is_file():
                raise AssertionError(f"missing distributed result: {path}")
            if sha256(path) != expected:
                raise AssertionError(f"result hash mismatch: {path}")
            packaged += 1

    freeze = json.loads((ROOT / "configs/scientific_freeze_manifest.json").read_text())
    identities = {
        ROOT / "configs/hairlab_roles.csv": freeze["hairlab"]["roles_csv_sha256"],
        ROOT / "configs/hairlab_roles_manifest.json": freeze["hairlab"]["roles_manifest_sha256"],
        ROOT / "results/hairlab_frontier_v2/manifest.json": freeze["hairlab"]["result_manifest_sha256"],
        ROOT / "results/hairlab_frontier_v2/summary.json": freeze["hairlab"]["result_summary_sha256"],
        ROOT / "configs/rh20t_roles.csv": freeze["rh20t"]["roles_csv_sha256"],
        ROOT / "configs/rh20t_roles_manifest.json": freeze["rh20t"]["roles_manifest_sha256"],
        ROOT / "results/rh20t_case_v1/manifest.json": freeze["rh20t"]["result_manifest_sha256"],
    }
    manifest_dirs = {
        "controlled_factorial": "controlled_factorial_v2",
        "controlled_cost": "controlled_cost_v2",
        "controlled_observability": "controlled_observability_v2",
        "theory": "theory_v3",
        "method_comparison": "method_comparison_v2",
    }
    for key, directory in manifest_dirs.items():
        identities[ROOT / "results" / directory / "manifest.json"] = freeze[
            "authoritative_result_manifests"
        ][key]
    for name, protocol, script in (
        ("uconn_policy_calibration_v1_1", "POLICY_CALIBRATION_PROTOCOL", "run_policy_calibration"),
        ("uconn_locked_evaluation_v1", "LOCKED_EVALUATION_PROTOCOL", "run_locked_evaluation"),
    ):
        uconn = json.loads((ROOT / "results/real_data_v1" / name / "manifest.json").read_text())
        identities[ROOT / "configs" / f"{protocol}.json"] = uconn["protocol_sha256"]
        identities[ROOT / "scripts/real_data/uconn" / f"{script}.py"] = uconn["runner_sha256"]
    for path, expected in identities.items():
        if sha256(path) != expected:
            raise AssertionError(f"frozen identity mismatch: {path}")
    record(
        checks,
        "IR-HASH",
        "exact SHA-256 comparison for packaged result files and frozen manifests",
        {"packaged_result_files": packaged, "excluded_row_level_files": omitted},
    )


def verify_theory(checks: list[dict[str, Any]]) -> None:
    directory = ROOT / "results/theory_v3"
    sharp = pd.read_csv(directory / "tv_sharpness.csv")
    for row in sharp.itertuples(index=False):
        retention = min(1.0, row.tv / (1.0 - 2.0 * row.alpha))
        close(row.retention, retention, "sharp retention")
        close(row.bound, retention, "sharp bound")
        close(row.slack, 0.0, "sharpness slack")
        close(row.P_correct_mass + row.P_error_mass + row.P_refusal_mass, 1.0, "P mass")
        close(row.Q_correct_mass + row.Q_error_mass + row.Q_refusal_mass, 1.0, "Q mass")
        if retention > 0.0:
            close(row.P_error_mass / retention, row.attained_conditional_error, "P risk")
            close(row.Q_error_mass / retention, row.attained_conditional_error, "Q risk")

    power = pd.read_csv(directory / "certification_power.csv")
    for row in power.itertuples(index=False):
        maximum = allowable_failures(int(row.accepted_units), 0.20, 0.05)
        probability = 0.0 if maximum is None else float(
            binom.cdf(maximum, int(row.accepted_units), row.true_risk)
        )
        close(row.certification_power, probability, "certification power")
        close(row.false_stop_probability, 1.0 - probability, "false stop")
        if row.true_risk > 0.20:
            close(row.unsafe_false_authorization, probability, "unsafe authorization")

    planning = pd.read_csv(directory / "predictive_planning_validation.csv")
    for row in planning.itertuples(index=False):
        total = int(row.initial_accepted + row.additional_units)
        maximum = allowable_failures(total, 0.20, 0.05)
        if maximum is None:
            raise AssertionError("planning result has no certifiable outcome count")
        probability = float(
            binom.cdf(maximum - int(row.initial_failures), int(row.additional_units), row.design_risk)
        )
        close(row.exact_success_probability, probability, "planning probability")
        if row.absolute_validation_error > MC_ATOL:
            raise AssertionError("planning Monte Carlo validation exceeds tolerance")
    record(
        checks,
        "IR-THEORY",
        "direct probability-law, mass-identity, and planning recomputation",
        {"sharpness_rows": len(sharp), "power_rows": len(power), "planning_rows": len(planning)},
    )


def verify_factorial(checks: list[dict[str, Any]]) -> None:
    directory = ROOT / "results/controlled_factorial_v2"
    cells = pd.read_csv(directory / "cell_certificates.csv")
    thresholds = pd.read_csv(directory / "fixed_threshold_registry.csv")
    monotone = pd.read_csv(directory / "monotonicity_audit.csv")
    raw_monotone = pd.read_csv(directory / "raw_monotonicity_audit.csv")
    manifest = json.loads((directory / "manifest.json").read_text())

    if len(cells) != 64 or cells.cell_id.nunique() != 64:
        raise AssertionError("factorial cell count mismatch")
    if len(thresholds) != manifest["threshold_count_per_cell"]:
        raise AssertionError("fixed threshold count mismatch")
    if int(cells.policy_active.sum()) != 30:
        raise AssertionError("factorial active cell count mismatch")
    if int(raw_monotone.violation.sum()) != 15 or int(monotone.violation.sum()) != 0:
        raise AssertionError("factorial monotonicity audit mismatch")
    if not np.allclose(
        cells.operational_safe_retention,
        cells.operational_accepted_units / cells.unit_count,
        rtol=0.0,
        atol=ATOL,
    ):
        raise AssertionError("operational retention aggregate mismatch")
    if not np.allclose(
        cells.raw_safe_retention,
        cells.raw_accepted_units / cells.unit_count,
        rtol=0.0,
        atol=ATOL,
    ):
        raise AssertionError("raw retention aggregate mismatch")
    for row in cells.itertuples(index=False):
        close(
            row.threshold_delta_bonferroni,
            row.cell_delta / len(thresholds),
            "per-threshold delta",
        )
    record(
        checks,
        "IR-FACTORIAL",
        "per-cell certificate denominators, fixed thresholds, and monotonicity summaries",
        {
            "cells": len(cells),
            "active_cells": int(cells.policy_active.sum()),
            "raw_violations": int(raw_monotone.violation.sum()),
            "operational_violations": int(monotone.violation.sum()),
        },
    )


def verify_cost(checks: list[dict[str, Any]]) -> None:
    directory = ROOT / "results/controlled_cost_v2"
    cells = pd.read_csv(directory / "cell_cost_certificates.csv")
    manifest = json.loads((directory / "manifest.json").read_text())
    radius = 11.0 * sqrt(log(1.0 / (0.025 / 64.0)) / (2.0 * manifest["evaluation_units_per_cell"]))
    for row in cells.itertuples(index=False):
        close(row.regret_upper_hoeffding, row.paired_mean_regret + radius, "Hoeffding regret bound")
        if bool(row.cost_benefit_certified) != bool(row.regret_upper_hoeffding < 0.0):
            raise AssertionError("cost-benefit certificate flag mismatch")
    count = int(cells.cost_benefit_certified.sum())
    if len(cells) != manifest["registered_cell_count"] or count != 22:
        raise AssertionError("cost-benefit cell count mismatch")
    record(
        checks,
        "IR-COST",
        "per-cell Hoeffding bound and cost-benefit certificate recomputation",
        {"cells": len(cells), "authorized_cells": count, "hoeffding_radius": radius},
    )


def verify_observability(checks: list[dict[str, Any]]) -> None:
    directory = ROOT / "results/controlled_observability_v2"
    scenarios = pd.read_csv(directory / "scenario_certificates.csv")
    manifest = json.loads((directory / "manifest.json").read_text())
    log_constant = 2.0 * log(2.0) + log1p(-2.0 * np.exp(-2.0 * log(2.0)))
    for row in scenarios.itertuples(index=False):
        radius = sqrt(
            2.0
            * (log_constant - log(row.tv_delta / 2.0))
            / row.observability_units_per_world
        )
        close(row.tv_lower, max(0.0, row.empirical_tv - radius), "TV lower bound")
        close(row.tv_upper, min(1.0, row.empirical_tv + radius), "TV upper bound")
        close(
            row.retention_ceiling,
            min(1.0, row.tv_upper / (1.0 - 2.0 * row.target_risk)),
            "retention ceiling",
        )
        for failures, upper in (
            (row.P_failures, row.P_risk_upper),
            (row.Q_failures, row.Q_risk_upper),
        ):
            close(
                upper,
                cp_upper(int(failures), int(row.risk_units_per_world), row.risk_delta_per_world),
                "world risk upper bound",
            )
    if int(scenarios.policy_active.sum()) != manifest["active_scenarios"]:
        raise AssertionError("observability active scenario count mismatch")
    record(
        checks,
        "IR-OBSERVABILITY",
        "aggregate TV bound, retention ceiling, and exact risk endpoints",
        {"scenarios": len(scenarios)},
    )


def binomial_interval(successes: int, trials: int, delta: float = 0.05) -> tuple[float, float]:
    lower = 0.0 if successes == 0 else float(beta.ppf(delta / 2.0, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1.0 - delta / 2.0, successes + 1, trials - successes))
    return lower, upper


def verify_method_comparison(checks: list[dict[str, Any]]) -> None:
    directory = ROOT / "results/method_comparison_v2"
    repetitions = pd.read_csv(directory / "selection_repetitions.csv")
    summary = pd.read_csv(directory / "selection_comparison.csv")
    output = []
    for method, group in repetitions.groupby("method", sort=True):
        reported = summary.loc[summary.method.eq(method)].iloc[0]
        false_count = int(group.false_authorization.sum())
        authorized = int(group.authorized.sum())
        rate = false_count / len(group)
        lower, upper = binomial_interval(false_count, len(group))
        close(reported.false_authorization_rate, rate, "false authorization rate")
        close(reported.authorization_rate, authorized / len(group), "certification rate")
        close(reported.mean_reported_retention, group.selected_retention.mean(), "mean retention")
        output.append(
            {
                "method": method,
                "repetitions": len(group),
                "false_authorization_rate": rate,
                "false_authorization_cp95_lower": lower,
                "false_authorization_cp95_upper": upper,
                "authorization_rate": authorized / len(group),
            }
        )
    record(
        checks,
        "IR-METHOD-COMPARISON",
        "repetition-level rates and exact binomial intervals",
        output,
    )


def role_counts(path: Path, unit: str, role: str) -> dict[str, int]:
    frame = pd.read_csv(path)
    if frame[unit].duplicated().any():
        raise AssertionError(f"duplicate role unit in {path.name}")
    return {str(key): int(value) for key, value in frame.groupby(role).size().items()}


def verify_hairlab(checks: list[dict[str, Any]]) -> None:
    roles_path = ROOT / "configs/hairlab_roles.csv"
    role_manifest = json.loads((ROOT / "configs/hairlab_roles_manifest.json").read_text())
    roles = pd.read_csv(roles_path)
    counts = role_counts(roles_path, "cell_id", "role")
    if counts != role_manifest["role_counts"]:
        raise AssertionError("HAIRLAB role counts mismatch")
    summary = json.loads((ROOT / "results/hairlab_frontier_v2/summary.json").read_text())
    for filename, role, summary_key in (
        ("policy_calibration_cells.csv", "policy_calibration", "policy_certificate"),
        ("locked_evaluation_cells.csv", "locked_evaluation", "evaluation_summary"),
    ):
        frame = pd.read_csv(ROOT / "results/hairlab_frontier_v2" / filename)
        expected_cells = set(roles.loc[roles.role.eq(role), "cell_id"])
        if len(frame) != counts[role] or set(frame.cell_id) != expected_cells or not frame.role.eq(role).all():
            raise AssertionError("HAIRLAB physical-cell result count mismatch")
        assert frame.tolerance.eq(0.05).all()
        assert frame.acted.equals(frame.interval_half_width.le(frame.tolerance))
        assert frame.failure.equals(frame.absolute_error.gt(frame.tolerance))
        assert frame.covered.equals(frame.absolute_error.le(frame.interval_half_width))
        acted = frame.loc[frame.acted]
        failures = int(acted.failure.sum())
        target = summary[summary_key]
        if len(acted) != target["accepted_units"] or failures != target["failures"]:
            raise AssertionError("HAIRLAB certificate row mismatch")
        rate = len(acted) / len(frame) if summary_key == "evaluation_summary" else failures / len(acted)
        close(target["retention" if summary_key == "evaluation_summary" else "empirical_risk"], rate, "HAIRLAB rate")
        close(target["risk_upper"], cp_upper(failures, len(acted), 0.05), "HAIRLAB risk upper")
        rmse = target["rmse"] if summary_key == "evaluation_summary" else summary["policy_full_rmse"]
        close(rmse, sqrt(np.mean(frame.absolute_error ** 2)), "HAIRLAB RMSE")
        if summary_key == "evaluation_summary":
            close(target["mae"], frame.absolute_error.mean(), "HAIRLAB MAE")
            close(target["interval_coverage"], frame.covered.mean(), "HAIRLAB coverage")
            close(target["mean_half_width"], frame.interval_half_width.mean(), "HAIRLAB width")
    record(
        checks,
        "IR-HAIRLAB",
        "role disjointness, per-cell certificate rows, and evaluation summaries",
        {"role_counts": counts},
    )


def verify_rh20t(checks: list[dict[str, Any]]) -> None:
    roles_path = ROOT / "configs/rh20t_roles.csv"
    role_manifest = json.loads((ROOT / "configs/rh20t_roles_manifest.json").read_text())
    counts = role_counts(roles_path, "task_id", "role")
    if counts != role_manifest["role_counts"]:
        raise AssertionError("RH20T role counts mismatch")
    directory = ROOT / "results/rh20t_case_v1"
    certificates = pd.read_csv(directory / "condition_certificates.csv")
    manifest = json.loads((directory / "manifest.json").read_text())
    if len(certificates) != len(manifest["registered_conditions"]):
        raise AssertionError("RH20T condition count mismatch")
    if set(certificates.condition) != set(manifest["registered_conditions"]):
        raise AssertionError("RH20T registered condition mismatch")
    coverage = json.loads((directory / "grouped_coverage.json").read_text())
    assert coverage["condition"] == "nominal"
    assert coverage["blocks"] == {"covered": 103, "total": 106}
    assert coverage["tasks"] == {"covered": 29, "total": 32}
    if manifest["evaluation_consumed"] or certificates.policy_active.any():
        raise AssertionError("RH20T negative gate contract mismatch")
    if not np.allclose(certificates.operational_safe_retention, 0.0, rtol=0.0, atol=ATOL):
        raise AssertionError("RH20T refusal retention mismatch")
    record(
        checks,
        "IR-RH20T",
        "task-role counts, registered conditions, and negative certificate gate",
        {"role_counts": counts, "conditions": len(certificates), "grouped_coverage": coverage, "evaluation_consumed": False},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    verify_hashes(checks)
    verify_theory(checks)
    verify_factorial(checks)
    verify_cost(checks)
    verify_observability(checks)
    verify_method_comparison(checks)
    verify_hairlab(checks)
    verify_rh20t(checks)
    payload = {
        "audit_id": "FARC-INDEPENDENT-PACKAGED-RESULT-RECOMPUTE-V1",
        "status": "VERIFIED_WITHIN_SCOPE",
        "scope": "included aggregate and per-cell outputs, packaged role tables, and frozen identities",
        "production_imports_allowed": False,
        "row_level_data_excluded": True,
        "tolerances": {
            "deterministic_float_absolute": ATOL,
            "reported_monte_carlo_absolute_validation_error": MC_ATOL,
        },
        "checks": checks,
        "residual_risks": [
            "Excluded per-unit rows prevent reaggregation of factorial, cost, observability, and RH20T task-level results.",
            "Packaged aggregate checks do not establish raw-source semantics or field transport.",
            "HAIRLAB remains a single-cohort forecast-release result under its frozen tolerance.",
            "RH20T remains a negative task-level sensing case without locked evaluation.",
        ],
    }
    report_path = args.output / "independent_recompute.json"
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {"status": payload["status"], "checks": len(checks), "output": str(report_path)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
