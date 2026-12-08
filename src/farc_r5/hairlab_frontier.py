"""Frozen landmark-only HAIRLAB physical-cell certifiability frontier."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .planning import BinomialCertificate, clopper_pearson_upper
from .theory_extensions import minimum_predictive_followup_units


PROTOCOL_ID = "FARC-R5-HAIRLAB-FRONTIER-V1"
CYCLE_SHA256 = "18282000be8959d154a7fe5d3cd40acd64ce50084398013df1c33676bde985ff"
ROLES_SHA256 = "b9c4ff96efb4e5de0a46e1a1925d60cea1df64ed92403ee9fe266c8801fb247d"
LANDMARK = 50
TARGET_CYCLE = 100
RIDGE_PENALTY = 10.0
INTERVAL_QUANTILE = 0.90
ACTION_TOLERANCE = 0.05
TARGET_RISK = 0.20
DELTA = 0.05
FIXED_CYCLES = (1, 10, 20, 30, 40, 50)
SIGNAL_COLUMNS = (
    "voltage_mean",
    "voltage_std",
    "current_mean",
    "current_std",
    "temperature_mean",
    "temperature_std",
    "internal_resistance_mean",
    "internal_resistance_std",
    "duration",
    "waveform_count",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return float("nan")
    centered = x[valid] - x[valid].mean()
    denominator = float(np.dot(centered, centered))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(centered, y[valid] - y[valid].mean()) / denominator)


def _summary(cycles: pd.DataFrame, column: str) -> dict[str, float]:
    values = cycles[column].to_numpy(dtype=np.float64)
    index = cycles["cycle_index"].to_numpy(dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {
            f"{column}_prefix_mean": float("nan"),
            f"{column}_prefix_std": float("nan"),
            f"{column}_prefix_last": float("nan"),
            f"{column}_prefix_slope": float("nan"),
        }
    return {
        f"{column}_prefix_mean": float(np.mean(finite)),
        f"{column}_prefix_std": float(np.std(finite)),
        f"{column}_prefix_last": float(finite[-1]),
        f"{column}_prefix_slope": _slope(index, values),
    }


def load_prefix_features(cycle_path: Path, cell_ids: set[str]) -> pd.DataFrame:
    usecols = (
        "cohort",
        "cell_id",
        "cycle_index",
        "capacity_ratio",
        *SIGNAL_COLUMNS,
    )
    chunks = []
    for chunk in pd.read_csv(cycle_path, usecols=usecols, chunksize=50_000):
        selected = chunk.loc[
            chunk.cohort.eq("hairlab")
            & chunk.cell_id.astype(str).isin(cell_ids)
            & chunk.cycle_index.le(LANDMARK)
        ]
        if len(selected):
            chunks.append(selected)
    prefix = pd.concat(chunks, ignore_index=True)
    rows = []
    for cell_id, cycles in prefix.groupby("cell_id", sort=True):
        cycles = cycles.sort_values("cycle_index")
        capacity = cycles.set_index("cycle_index")["capacity_ratio"]
        row: dict[str, object] = {"cell_id": str(cell_id)}
        for cycle in FIXED_CYCLES:
            row[f"capacity_cycle_{cycle}"] = float(capacity.get(cycle, np.nan))
        row.update(_summary(cycles, "capacity_ratio"))
        for column in SIGNAL_COLUMNS:
            row.update(_summary(cycles, column))
        rows.append(row)
    result = pd.DataFrame(rows)
    if set(result.cell_id) != cell_ids:
        raise ValueError("prefix feature extraction did not resolve every frozen cell")
    return result


def load_targets(cycle_path: Path, allowed_cells: set[str]) -> pd.Series:
    """Convert only selected role’s cycle-100 outcomes to numeric values."""
    records: dict[str, float] = {}
    for chunk in pd.read_csv(
        cycle_path,
        usecols=("cohort", "cell_id", "cycle_index", "capacity_ratio"),
        chunksize=50_000,
        dtype={"cell_id": str},
    ):
        selected = chunk.loc[
            chunk.cohort.eq("hairlab")
            & chunk.cell_id.isin(allowed_cells)
            & chunk.cycle_index.eq(TARGET_CYCLE),
            ("cell_id", "capacity_ratio"),
        ]
        for row in selected.itertuples(index=False):
            if row.cell_id in records:
                raise ValueError(f"duplicate target for {row.cell_id}")
            value = float(row.capacity_ratio)
            if not np.isfinite(value):
                raise ValueError(f"nonfinite target for {row.cell_id}")
            records[row.cell_id] = value
    if set(records) != allowed_cells:
        raise ValueError("target extraction did not resolve every cell in the selected role")
    return pd.Series(records, name="target_cycle_100", dtype=np.float64)


def load_roles(roles_path: Path) -> pd.DataFrame:
    if _sha256(roles_path) != ROLES_SHA256:
        raise ValueError("role registry hash mismatch")
    roles = pd.read_csv(roles_path, dtype=str)
    expected = {"fit": 28, "interval_development": 14, "policy_calibration": 20, "locked_evaluation": 15}
    if roles.groupby("role").size().to_dict() != expected:
        raise ValueError("role counts differ from frozen protocol")
    if roles.cell_id.nunique() != 77:
        raise ValueError("role registry must contain 77 unique cells")
    return roles


@dataclass
class RidgeState:
    feature_names: list[str]
    keep: np.ndarray
    impute: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    intercept: float
    inverse_information: np.ndarray


def fit_ridge(frame: pd.DataFrame, targets: pd.Series, features: list[str]) -> RidgeState:
    aligned = frame.set_index("cell_id").loc[targets.index, features]
    raw = aligned.to_numpy(dtype=np.float64)
    keep = ~np.all(~np.isfinite(raw), axis=0)
    retained = raw[:, keep]
    impute = np.nanmedian(retained, axis=0)
    retained = np.where(np.isfinite(retained), retained, impute)
    mean = retained.mean(axis=0)
    scale = retained.std(axis=0)
    scale[scale == 0.0] = 1.0
    x = (retained - mean) / scale
    y = targets.to_numpy(dtype=np.float64)
    intercept = float(y.mean())
    information = x.T @ x + RIDGE_PENALTY * np.eye(x.shape[1])
    inverse = np.linalg.inv(information)
    beta = inverse @ x.T @ (y - intercept)
    return RidgeState(features, keep, impute, mean, scale, beta, intercept, inverse)


def predict_ridge(state: RidgeState, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    raw = frame[state.feature_names].to_numpy(dtype=np.float64)[:, state.keep]
    values = np.where(np.isfinite(raw), raw, state.impute)
    x = (values - state.mean) / state.scale
    prediction = state.intercept + x @ state.beta
    leverage = np.sqrt(1.0 + np.einsum("ij,jk,ik->i", x, state.inverse_information, x))
    return prediction, leverage


def _quantile_higher(values: np.ndarray, probability: float) -> float:
    return float(np.quantile(values, probability, method="higher"))


def _evaluate_role(
    role_frame: pd.DataFrame,
    targets: pd.Series,
    state: RidgeState,
    residual_quantile: float,
) -> pd.DataFrame:
    ordered = role_frame.set_index("cell_id").loc[targets.index]
    prediction, leverage = predict_ridge(state, ordered)
    half_width = residual_quantile * leverage
    error = np.abs(targets.to_numpy() - prediction)
    return pd.DataFrame(
        {
            "cell_id": targets.index,
            "prediction": prediction,
            "target": targets.to_numpy(),
            "absolute_error": error,
            "leverage": leverage,
            "interval_half_width": half_width,
            "acted": half_width <= ACTION_TOLERANCE,
            "failure": error > ACTION_TOLERANCE,
            "covered": error <= half_width,
        }
    )


def _feature_groups(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    baseline = [
        column
        for column in frame.columns
        if column.startswith("capacity_cycle_") or column.startswith("capacity_ratio_prefix_")
    ]
    full = baseline + [column for column in frame.columns if column not in {"cell_id", *baseline}]
    return baseline, full


def run_hairlab_frontier(cycle_path: Path, roles_path: Path) -> tuple[dict[str, object], dict[str, pd.DataFrame]]:
    if _sha256(cycle_path) != CYCLE_SHA256:
        raise ValueError("cycle table hash mismatch")
    roles = load_roles(roles_path)
    role_cells = {
        role: set(group.cell_id.astype(str)) for role, group in roles.groupby("role")
    }
    all_cells = set(roles.cell_id.astype(str))
    features = load_prefix_features(cycle_path, all_cells)
    baseline_features, full_features = _feature_groups(features)

    preevaluation_cells = role_cells["fit"] | role_cells["interval_development"] | role_cells["policy_calibration"]
    targets = load_targets(cycle_path, preevaluation_cells)
    fit_targets = targets.loc[sorted(role_cells["fit"])]
    development_targets = targets.loc[sorted(role_cells["interval_development"])]
    policy_targets = targets.loc[sorted(role_cells["policy_calibration"])]

    baseline_state = fit_ridge(features, fit_targets, baseline_features)
    full_state = fit_ridge(features, fit_targets, full_features)
    development_frame = features.loc[features.cell_id.isin(role_cells["interval_development"])]
    full_dev_prediction, full_dev_leverage = predict_ridge(
        full_state, development_frame.set_index("cell_id").loc[development_targets.index]
    )
    standardized_residual = np.abs(development_targets.to_numpy() - full_dev_prediction) / full_dev_leverage
    residual_quantile = _quantile_higher(standardized_residual, INTERVAL_QUANTILE)

    policy_frame = features.loc[features.cell_id.isin(role_cells["policy_calibration"])]
    policy = _evaluate_role(policy_frame, policy_targets, full_state, residual_quantile)
    ordered_policy = policy_frame.set_index("cell_id").loc[policy_targets.index]
    baseline_policy_prediction, _ = predict_ridge(baseline_state, ordered_policy)
    acted = policy.loc[policy.acted]
    failures = int(acted.failure.sum())
    accepted = int(len(acted))
    certificate = BinomialCertificate(failures, accepted, TARGET_RISK, DELTA).as_dict()
    policy_baseline_rmse = float(
        np.sqrt(np.mean((policy_targets.to_numpy() - baseline_policy_prediction) ** 2))
    )
    policy_full_rmse = float(
        np.sqrt(np.mean((policy.target - policy.prediction) ** 2))
    )

    baseline_dev_prediction, _ = predict_ridge(
        baseline_state, development_frame.set_index("cell_id").loc[development_targets.index]
    )
    signal_value = float(
        np.mean((development_targets.to_numpy() - baseline_dev_prediction) ** 2)
        - np.mean((development_targets.to_numpy() - full_dev_prediction) ** 2)
    )

    outputs: dict[str, pd.DataFrame] = {"policy_calibration_cells": policy}
    evaluation_consumed = bool(certificate["certified"] and accepted > 0)
    evaluation_summary: dict[str, object] | None = None
    if evaluation_consumed:
        evaluation_targets = load_targets(cycle_path, role_cells["locked_evaluation"])
        evaluation_frame = features.loc[features.cell_id.isin(role_cells["locked_evaluation"])]
        evaluation = _evaluate_role(
            evaluation_frame, evaluation_targets, full_state, residual_quantile
        )
        ordered_evaluation = evaluation_frame.set_index("cell_id").loc[
            evaluation_targets.index
        ]
        baseline_evaluation_prediction, _ = predict_ridge(
            baseline_state, ordered_evaluation
        )
        outputs["locked_evaluation_cells"] = evaluation
        eval_acted = evaluation.loc[evaluation.acted]
        eval_failures = int(eval_acted.failure.sum())
        evaluation_summary = {
            "retention": float(evaluation.acted.mean()),
            "accepted_units": int(len(eval_acted)),
            "failures": eval_failures,
            "empirical_selective_risk": (
                float(eval_failures / len(eval_acted)) if len(eval_acted) else None
            ),
            "risk_upper": clopper_pearson_upper(eval_failures, len(eval_acted), DELTA),
            "rmse": float(np.sqrt(np.mean((evaluation.target - evaluation.prediction) ** 2))),
            "mae": float(np.mean(evaluation.absolute_error)),
            "interval_coverage": float(evaluation.covered.mean()),
            "mean_half_width": float(evaluation.interval_half_width.mean()),
            "baseline_rmse": float(
                np.sqrt(
                    np.mean(
                        (evaluation_targets.to_numpy() - baseline_evaluation_prediction)
                        ** 2
                    )
                )
            ),
            "full_minus_baseline_mse": float(
                np.mean((evaluation.target - evaluation.prediction) ** 2)
                - np.mean(
                    (evaluation_targets.to_numpy() - baseline_evaluation_prediction) ** 2
                )
            ),
        }

    predictive_plan = None
    if not certificate["certified"]:
        design_risk = min(0.10, max(0.01, failures / accepted if accepted else 0.10))
        if design_risk < TARGET_RISK:
            plan = minimum_predictive_followup_units(
                failures,
                accepted,
                design_risk,
                target_risk=TARGET_RISK,
                delta=DELTA,
                beta=0.20,
            )
            predictive_plan = plan.__dict__ if plan else None

    summary = {
        "protocol_id": PROTOCOL_ID,
        "cycle_table_sha256": CYCLE_SHA256,
        "roles_sha256": ROLES_SHA256,
        "landmark_cycle": LANDMARK,
        "target_cycle": TARGET_CYCLE,
        "fit_cells": 28,
        "interval_development_cells": 14,
        "policy_calibration_cells": 20,
        "locked_evaluation_cells": 15,
        "baseline_feature_count": len(baseline_features),
        "full_feature_count": len(full_features),
        "full_retained_feature_count": int(full_state.keep.sum()),
        "residual_quantile": residual_quantile,
        "development_signal_value_mse_reduction": signal_value,
        "policy_retention": accepted / 20,
        "policy_accepted_units": accepted,
        "policy_failures": failures,
        "policy_baseline_rmse": policy_baseline_rmse,
        "policy_full_rmse": policy_full_rmse,
        "policy_certificate": certificate,
        "evaluation_consumed": evaluation_consumed,
        "evaluation_summary": evaluation_summary,
        "predictive_evidence_plan": predictive_plan,
    }
    return summary, outputs


def write_hairlab_frontier(cycle_path: Path, roles_path: Path, output: Path) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=False)
    summary, tables = run_hairlab_frontier(cycle_path, roles_path)
    release_columns = [
        "cell_id", "role", "absolute_error", "interval_half_width",
        "acted", "failure", "covered", "tolerance",
    ]
    for name, table in tables.items():
        cell_results = table.assign(role=name.removesuffix("_cells"), tolerance=ACTION_TOLERANCE)
        cell_results[release_columns].to_csv(output / f"{name}.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "evaluation_consumed": summary["evaluation_consumed"],
        "files": {
            filename: _sha256(output / filename)
            for filename in ["summary.json", *(f"{name}.csv" for name in tables)]
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return summary
