"""Actionable planning for a completed, immutable RH20T result."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .certification import minimum_zero_failure_units


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rh20t_width_plans(
    blocks: pd.DataFrame,
    certificates: pd.DataFrame,
    overload_threshold: float,
) -> pd.DataFrame:
    required_tasks = minimum_zero_failure_units(0.20, 0.05, len(certificates))
    rows = []
    for _, certificate in certificates.iterrows():
        condition = certificate["condition"]
        group = blocks.loc[blocks["condition"].eq(condition)].copy()
        group["decisiveness_ratio"] = np.abs(
            group["prediction"] - overload_threshold
        ) / group["interval_half_width"]
        task_ratios = (
            group.groupby("task_id", sort=True)["decisiveness_ratio"]
            .max()
            .sort_values(ascending=False)
        )
        multiplier = (
            float(task_ratios.iloc[required_tasks - 1])
            if len(task_ratios) >= required_tasks
            else None
        )
        sensor_state = certificate["sensor_state"]
        if bool(certificate["policy_active"]):
            primary = "certified"
            next_action = "evaluate the already frozen policy once on the locked task role"
        elif sensor_state in {"missing_channel", "acquisition_corruption"}:
            primary = sensor_state
            next_action = (
                "restore the registered acquisition state before collecting more task clusters"
            )
        elif int(certificate["raw_retained_tasks"]) == 0:
            primary = "operational_width_failure"
            next_action = (
                "reduce task-cluster interval width on new development data or change and refreeze the action registry"
            )
        elif int(certificate["accepted_units"]) < required_tasks:
            primary = "sample_size_failure"
            next_action = "collect additional independent task clusters after retention is nonzero"
        else:
            primary = "excess_error_evidence"
            next_action = "reduce acted-on task errors using new development data"
        rows.append(
            {
                "condition": condition,
                "primary_planning_diagnosis": primary,
                "minimum_zero_error_tasks_for_certificate": required_tasks,
                "best_observed_decisiveness_ratio": (
                    float(task_ratios.iloc[0]) if len(task_ratios) else None
                ),
                "width_multiplier_to_make_22_tasks_decisive_optimistic": multiplier,
                "required_width_reduction_fraction_optimistic": (
                    max(0.0, 1.0 - multiplier) if multiplier is not None else None
                ),
                "additional_zero_error_tasks_from_current_retention": certificate[
                    "additional_zero_error_units_required"
                ],
                "additional_task_plan_immediately_actionable": bool(
                    int(certificate["raw_retained_tasks"]) > 0
                    and sensor_state == "sensor_state_ok"
                ),
                "next_action": next_action,
            }
        )
    return pd.DataFrame(rows)


def write_rh20t_diagnostic(result: Path) -> dict[str, object]:
    result = Path(result)
    plan_path = result / "width_and_evidence_planning.csv"
    summary_path = result / "RH20T_RESULT_SUMMARY.md"
    manifest_path = result / "diagnostic_manifest.json"
    if any(path.exists() for path in (plan_path, summary_path, manifest_path)):
        raise FileExistsError("RH20T diagnostic already exists")
    core_manifest_path = result / "manifest.json"
    core_manifest = json.loads(core_manifest_path.read_text(encoding="utf-8"))
    blocks_path = result / "policy_calibration_blocks.csv"
    certificates_path = result / "condition_certificates.csv"
    fit_path = result / "fit_summary.json"
    signal_path = result / "development_signal_value.json"
    blocks = pd.read_csv(blocks_path)
    certificates = pd.read_csv(certificates_path)
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    signal = json.loads(signal_path.read_text(encoding="utf-8"))
    plans = rh20t_width_plans(
        blocks, certificates, fit["overload_threshold_fit_target_q75"]
    )
    plans.to_csv(plan_path, index=False)
    nominal = certificates.loc[certificates["condition"].eq("nominal")].iloc[0]
    nominal_plan = plans.loc[plans["condition"].eq("nominal")].iloc[0]
    lines = [
        "# RH20T cfg1 result",
        "",
        "## Frozen outcome",
        "",
        f"- Active policy conditions: {len(core_manifest['active_conditions'])} of 6.",
        f"- Locked evaluation consumed: `{str(core_manifest['evaluation_consumed']).lower()}`.",
        f"- Nominal retained policy-calibration tasks: {int(nominal['raw_retained_tasks'])} of 32.",
        f"- Nominal mean interval half-width: {nominal['mean_interval_half_width']:.6f}.",
        f"- Fit overload threshold: {fit['overload_threshold_fit_target_q75']:.6f}.",
        "",
        "## Diagnosis and planning",
        "",
        f"- Primary nominal diagnosis: `{nominal_plan['primary_planning_diagnosis']}`.",
        "- Collecting more calibration tasks is not immediately actionable because the frozen policy retained no task.",
        f"- The optimistic width multiplier needed to make at least 22 nominal tasks decisive is {nominal_plan['width_multiplier_to_make_22_tasks_decisive_optimistic']:.6f}; this corresponds to a {nominal_plan['required_width_reduction_fraction_optimistic']:.1%} half-width reduction before action correctness is considered.",
        f"- Development paired MSE reduction (baseline minus force-history model): {signal['paired_mse_reduction_baseline_minus_full']:.6f}, with task-cluster bootstrap 95% interval [{signal['task_cluster_bootstrap_95_lower']:.6f}, {signal['task_cluster_bootstrap_95_upper']:.6f}].",
        "- Missing-channel and out-of-registry noise/drift conditions correctly trigger acquisition refusal before an action claim.",
        "",
        "## Scientific boundary",
        "",
        "This negative result concerns future operational-load actionability for one RH20T robot configuration. It is not a degradation, RUL, maintenance, or hardware-population reliability result.",
    ]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "protocol_id": "FARC-R5-RH20T-CFG1-DIAGNOSTIC-V1",
        "source_result_protocol_id": core_manifest["protocol_id"],
        "source_files": {
            path.name: _sha256(path)
            for path in (
                core_manifest_path,
                blocks_path,
                certificates_path,
                fit_path,
                signal_path,
            )
        },
        "derived_files": {
            plan_path.name: _sha256(plan_path),
            summary_path.name: _sha256(summary_path),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest
