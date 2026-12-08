"""Frozen RH20T cfg1 operational-load and refusal experiment."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from .planning import BinomialCertificate
from .rh20t_roles import ARCHIVE_SHA256, ROLE_COUNTS
from .sensor_diagnosis import SensorStateInputs, diagnose_sensor_state


CONDITIONS = (
    "nominal",
    "downsample_10x",
    "additive_noise",
    "linear_drift",
    "missing_force_channel",
    "combined_degradation",
)
HISTORY_MS = 2_000
FUTURE_MS = 2_000
MIN_HF_ROWS = 100
MIN_LOW_FREQUENCY_ROWS = 20
RIDGE_PENALTY = 10.0
INTERVAL_MIS_COVERAGE = 0.10
TARGET_TASK_RISK = 0.20
FAMILY_DELTA = 0.05


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("summary requires at least two rows")
    q25, median, q75 = np.quantile(values, [0.25, 0.50, 0.75], axis=0)
    return np.concatenate(
        (
            median,
            q75 - q25,
            np.max(values, axis=0) - np.min(values, axis=0),
            values[-1] - values[0],
            np.mean(np.abs(np.diff(values, axis=0)), axis=0),
        )
    ).astype(np.float64)


def _condition_force(
    force: np.ndarray,
    condition: str,
    channel_scale: np.ndarray,
    episode_key: str,
) -> np.ndarray | None:
    if condition == "missing_force_channel":
        return None
    output = force.copy()
    if condition in {"downsample_10x", "combined_degradation"}:
        output = output[::10]
    if condition in {"additive_noise", "combined_degradation"}:
        seed = int.from_bytes(
            hashlib.sha256(f"{episode_key}|{condition}|noise".encode()).digest()[:8],
            "little",
        )
        rng = np.random.default_rng(seed)
        output = output + rng.normal(
            0.0, 0.50 * channel_scale, size=output.shape
        )
    if condition in {"linear_drift", "combined_degradation"}:
        signs = np.where(
            np.frombuffer(
                hashlib.sha256(f"{episode_key}|{condition}|drift".encode()).digest()[:6],
                dtype=np.uint8,
            )
            % 2,
            1.0,
            -1.0,
        )
        ramp = np.linspace(0.0, 1.0, len(output), dtype=np.float64)[:, None]
        output = output + ramp * signs * 0.75 * channel_scale
    return output


def _episode_components(
    arrays: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | str:
    hf_time = arrays["hf_timestamp_ms"]
    joint_time = arrays["joint_timestamp_ms"]
    gripper_time = arrays["gripper_timestamp_ms"]
    if not len(hf_time) or not len(joint_time) or not len(gripper_time):
        return "empty_required_stream"
    origin = max(int(hf_time[0]), int(joint_time[0]), int(gripper_time[0]))
    history_end = origin + HISTORY_MS
    future_end = history_end + FUTURE_MS
    history_hf = (hf_time >= origin) & (hf_time < history_end)
    future_hf = (hf_time >= history_end) & (hf_time < future_end)
    history_joint = (joint_time >= origin) & (joint_time < history_end)
    history_gripper = (gripper_time >= origin) & (gripper_time < history_end)
    if history_hf.sum() < MIN_HF_ROWS or future_hf.sum() < MIN_HF_ROWS:
        return "insufficient_high_frequency_rows"
    if (
        history_joint.sum() < MIN_LOW_FREQUENCY_ROWS
        or history_gripper.sum() < MIN_LOW_FREQUENCY_ROWS
    ):
        return "insufficient_synchronized_low_frequency_rows"
    return history_hf, future_hf, history_joint, history_gripper


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        return {name: loaded[name] for name in loaded.files}


def _extract_episode_rows(
    cache_root: Path,
    registry_rows: list[dict[str, str]],
    tasks: set[str],
    conditions: tuple[str, ...],
    channel_scale: np.ndarray | None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    records = []
    exclusions = []
    fit_force_scales = []
    for row in registry_rows:
        if row["task_id"] not in tasks or row["numeric_valid"] != "True":
            continue
        arrays = _load_npz(cache_root / row["numeric_file"])
        components = _episode_components(arrays)
        if isinstance(components, str):
            exclusions.append(
                {
                    "episode_key": row["episode_key"],
                    "task_id": row["task_id"],
                    "task_user_block_id": row["task_user_block_id"],
                    "reason": components,
                }
            )
            continue
        history_hf, future_hf, history_joint, _ = components
        force_history = arrays["hf_ft_zeroed"][history_hf]
        force_future = arrays["hf_ft_zeroed"][future_hf, :3]
        fit_force_scales.append(np.std(force_history, axis=0, ddof=1))
        baseline = np.concatenate(
            (
                _summary(arrays["hf_tcp"][history_hf]),
                _summary(arrays["joint_value"][history_joint, :7]),
            )
        )
        target = float(np.sqrt(np.mean(np.sum(force_future**2, axis=1))))
        effective_scale = (
            np.asarray(channel_scale, dtype=np.float64)
            if channel_scale is not None
            else np.ones(6, dtype=np.float64)
        )
        for condition in conditions:
            degraded = _condition_force(
                force_history,
                condition,
                effective_scale,
                row["episode_key"],
            )
            force_features = (
                np.full(30, np.nan, dtype=np.float64)
                if degraded is None
                else _summary(degraded)
            )
            record = {
                "episode_key": row["episode_key"],
                "task_id": row["task_id"],
                "task_user_block_id": row["task_user_block_id"],
                "condition": condition,
                "target": target,
            }
            record.update({f"b{index:03d}": value for index, value in enumerate(baseline)})
            record.update(
                {f"f{index:03d}": value for index, value in enumerate(force_features)}
            )
            records.append(record)
    scale_rows = np.asarray(fit_force_scales, dtype=np.float64)
    estimated_scale = (
        np.nanmedian(scale_rows, axis=0)
        if len(scale_rows)
        else np.ones(6, dtype=np.float64)
    )
    estimated_scale = np.where(
        np.isfinite(estimated_scale) & (estimated_scale > 1e-8),
        estimated_scale,
        1.0,
    )
    return pd.DataFrame(records), pd.DataFrame(exclusions), estimated_scale


def _aggregate_blocks(episodes: pd.DataFrame) -> pd.DataFrame:
    if episodes.empty:
        return pd.DataFrame()
    feature_columns = [
        column for column in episodes if column.startswith(("b", "f"))
    ]
    keys = ["task_id", "task_user_block_id", "condition"]
    features = episodes.groupby(keys, sort=True)[feature_columns].median()
    targets = episodes.groupby(keys, sort=True)["target"].quantile(0.90)
    counts = episodes.groupby(keys, sort=True).size().rename("eligible_episode_count")
    return pd.concat((features, targets, counts), axis=1).reset_index()


@dataclass
class RidgeModel:
    feature_columns: list[str]
    lower: np.ndarray
    upper: np.ndarray
    impute: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    y_center: float
    beta: np.ndarray
    gram_inverse: np.ndarray

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame[self.feature_columns].to_numpy(dtype=np.float64)
        values = np.where(np.isfinite(values), values, self.impute)
        values = np.clip(values, self.lower, self.upper)
        return (values - self.center) / self.scale

    def predict(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        values = self.transform(frame)
        prediction = self.y_center + values @ self.beta
        leverage = np.einsum("ij,jk,ik->i", values, self.gram_inverse, values)
        return prediction, np.sqrt(1.0 + np.maximum(leverage, 0.0))


def _fit_ridge(frame: pd.DataFrame, feature_columns: list[str]) -> RidgeModel:
    values = frame[feature_columns].to_numpy(dtype=np.float64)
    lower = np.nanquantile(values, 0.01, axis=0)
    upper = np.nanquantile(values, 0.99, axis=0)
    impute = np.nanmedian(values, axis=0)
    values = np.where(np.isfinite(values), values, impute)
    values = np.clip(values, lower, upper)
    center = values.mean(axis=0)
    scale = values.std(axis=0, ddof=1)
    scale = np.where(np.isfinite(scale) & (scale > 1e-10), scale, 1.0)
    standardized = (values - center) / scale
    target = frame["target"].to_numpy(dtype=np.float64)
    y_center = float(target.mean())
    gram = standardized.T @ standardized + RIDGE_PENALTY * np.eye(
        standardized.shape[1]
    )
    inverse = np.linalg.inv(gram)
    beta_value = inverse @ standardized.T @ (target - y_center)
    return RidgeModel(
        feature_columns,
        lower,
        upper,
        impute,
        center,
        scale,
        y_center,
        beta_value,
        inverse,
    )


def _cluster_conformal_quantile(
    frame: pd.DataFrame, prediction: np.ndarray, scale: np.ndarray
) -> tuple[float, pd.DataFrame, int]:
    scored = frame[["task_id", "task_user_block_id", "target"]].copy()
    scored["prediction"] = prediction
    scored["predictive_scale"] = scale
    scored["scaled_absolute_residual"] = np.abs(
        scored["target"] - prediction
    ) / scale
    tasks = (
        scored.groupby("task_id", sort=True)["scaled_absolute_residual"]
        .max()
        .reset_index(name="task_max_scaled_residual")
    )
    rank = ceil((len(tasks) + 1) * (1.0 - INTERVAL_MIS_COVERAGE))
    quantile = (
        float(np.sort(tasks["task_max_scaled_residual"].to_numpy())[rank - 1])
        if rank <= len(tasks)
        else float("inf")
    )
    return quantile, tasks, rank


def _task_decisions(
    frame: pd.DataFrame,
    model: RidgeModel,
    conformal_quantile: float,
    overload_threshold: float,
    expected_tasks: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction, scale = model.predict(frame)
    half_width = conformal_quantile * scale
    lower = prediction - half_width
    upper = prediction + half_width
    action = np.where(
        upper < overload_threshold,
        -1,
        np.where(lower > overload_threshold, 1, 0),
    )
    state = np.where(frame["target"].to_numpy() > overload_threshold, 1, -1)
    blocks = frame[["task_id", "task_user_block_id", "condition", "target"]].copy()
    blocks["prediction"] = prediction
    blocks["interval_lower"] = lower
    blocks["interval_upper"] = upper
    blocks["interval_half_width"] = half_width
    blocks["action"] = action
    blocks["true_state"] = state
    blocks["acted"] = action != 0
    blocks["action_failure"] = (action != 0) & (action != state)
    task_rows = []
    for task in sorted(expected_tasks):
        group = blocks.loc[blocks["task_id"].eq(task)]
        acted = group["acted"] if len(group) else pd.Series(dtype=bool)
        task_rows.append(
            {
                "task_id": task,
                "condition": frame["condition"].iloc[0] if len(frame) else None,
                "eligible_blocks": len(group),
                "acted_blocks": int(acted.sum()) if len(group) else 0,
                "raw_task_retained": bool(acted.any()) if len(group) else False,
                "task_failure": bool(group["action_failure"].any()) if len(group) else False,
                "mean_interval_half_width": (
                    float(group["interval_half_width"].mean())
                    if len(group)
                    else None
                ),
            }
        )
    return pd.DataFrame(task_rows), blocks


def _sensor_inputs(condition: str) -> SensorStateInputs:
    if condition == "missing_force_channel":
        return SensorStateInputs(False, False, False, False, None)
    if condition == "additive_noise":
        return SensorStateInputs(True, False, True, True, None)
    if condition == "linear_drift":
        return SensorStateInputs(True, True, False, True, None)
    if condition == "combined_degradation":
        return SensorStateInputs(True, False, False, True, None)
    return SensorStateInputs(True, True, True, True, None)


def _signal_value(
    frame: pd.DataFrame, baseline: RidgeModel, full: RidgeModel
) -> dict[str, object]:
    baseline_prediction, _ = baseline.predict(frame)
    full_prediction, _ = full.predict(frame)
    scored = frame[["task_id", "target"]].copy()
    scored["baseline_squared_error"] = (
        scored["target"].to_numpy() - baseline_prediction
    ) ** 2
    scored["full_squared_error"] = (
        scored["target"].to_numpy() - full_prediction
    ) ** 2
    tasks = scored.groupby("task_id", sort=True)[
        ["baseline_squared_error", "full_squared_error"]
    ].mean()
    difference = (
        tasks["baseline_squared_error"] - tasks["full_squared_error"]
    ).to_numpy()
    rng = np.random.default_rng(913013)
    bootstrap = np.empty(2_000, dtype=np.float64)
    for index in range(len(bootstrap)):
        bootstrap[index] = rng.choice(difference, size=len(difference), replace=True).mean()
    return {
        "role": "interval_calibration_development_diagnostic",
        "independent_task_clusters": len(tasks),
        "baseline_rmse": float(np.sqrt(tasks["baseline_squared_error"].mean())),
        "full_rmse": float(np.sqrt(tasks["full_squared_error"].mean())),
        "paired_mse_reduction_baseline_minus_full": float(difference.mean()),
        "task_cluster_bootstrap_95_lower": float(np.quantile(bootstrap, 0.025)),
        "task_cluster_bootstrap_95_upper": float(np.quantile(bootstrap, 0.975)),
        "bootstrap_seed": 913013,
    }


def _read_inputs(
    cache_root: Path, roles_csv: Path, roles_manifest_path: Path
) -> tuple[list[dict[str, str]], dict[str, set[str]], dict[str, object]]:
    cache_root = Path(cache_root)
    report = json.loads((cache_root / "audit_report.json").read_text(encoding="utf-8"))
    verification = json.loads(
        (cache_root / "independent_verification.json").read_text(encoding="utf-8")
    )
    if (
        report.get("archive_sha256") != ARCHIVE_SHA256
        or report.get("status") != "complete"
        or report.get("compressed_bytes_read") != report.get("archive_size_bytes")
        or verification.get("verification_status") != "passed"
        or verification.get("cache_key_sha256") != ARCHIVE_SHA256
    ):
        raise ValueError("cfg1 cache identity or independent verification failed")
    roles_manifest = json.loads(Path(roles_manifest_path).read_text(encoding="utf-8"))
    if (
        roles_manifest.get("source_archive_sha256") != ARCHIVE_SHA256
        or roles_manifest.get("source_episodes_csv_sha256")
        != _sha256(cache_root / "episodes.csv")
        or roles_manifest.get("roles_csv_sha256") != _sha256(Path(roles_csv))
    ):
        raise ValueError("frozen role identity failed")
    with (cache_root / "episodes.csv").open(newline="", encoding="utf-8") as handle:
        registry = list(csv.DictReader(handle))
    role_tasks = {role: set() for role, _ in ROLE_COUNTS}
    with Path(roles_csv).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            role_tasks[row["role"]].add(row["task_id"])
    if Counter({role: len(tasks) for role, tasks in role_tasks.items()}) != Counter(
        dict(ROLE_COUNTS)
    ):
        raise ValueError("frozen task role counts changed")
    return registry, role_tasks, roles_manifest


def run_rh20t_analysis(
    cache_root: Path, roles_csv: Path, roles_manifest_path: Path
) -> dict[str, object]:
    registry, role_tasks, roles_manifest = _read_inputs(
        cache_root, roles_csv, roles_manifest_path
    )
    cache_root = Path(cache_root)
    fit_episodes, fit_exclusions, force_scale = _extract_episode_rows(
        cache_root,
        registry,
        role_tasks["fit"],
        ("nominal",),
        None,
    )
    fit_blocks = _aggregate_blocks(fit_episodes)
    baseline_columns = sorted(
        column for column in fit_blocks if column.startswith("b")
    )
    force_columns = sorted(column for column in fit_blocks if column.startswith("f"))
    baseline_model = _fit_ridge(fit_blocks, baseline_columns)
    full_model = _fit_ridge(fit_blocks, baseline_columns + force_columns)
    overload_threshold = float(np.quantile(fit_blocks["target"], 0.75))

    interval_episodes, interval_exclusions, _ = _extract_episode_rows(
        cache_root,
        registry,
        role_tasks["interval_calibration"],
        ("nominal",),
        force_scale,
    )
    interval_blocks = _aggregate_blocks(interval_episodes)
    interval_prediction, interval_scale = full_model.predict(interval_blocks)
    conformal_quantile, interval_tasks, conformal_rank = _cluster_conformal_quantile(
        interval_blocks, interval_prediction, interval_scale
    )
    signal_value = _signal_value(interval_blocks, baseline_model, full_model)

    policy_episodes, policy_exclusions, _ = _extract_episode_rows(
        cache_root,
        registry,
        role_tasks["policy_calibration"],
        CONDITIONS,
        force_scale,
    )
    policy_blocks = _aggregate_blocks(policy_episodes)
    task_frames = {}
    block_frames = {}
    for condition in CONDITIONS:
        condition_blocks = policy_blocks.loc[
            policy_blocks["condition"].eq(condition)
        ].reset_index(drop=True)
        tasks, blocks = _task_decisions(
            condition_blocks,
            full_model,
            conformal_quantile,
            overload_threshold,
            role_tasks["policy_calibration"],
        )
        task_frames[condition] = tasks
        block_frames[condition] = blocks

    nominal_retained = set(
        task_frames["nominal"].loc[
            task_frames["nominal"]["raw_task_retained"], "task_id"
        ]
    )
    delta_condition = FAMILY_DELTA / len(CONDITIONS)
    certificates = []
    calibrated_tasks = []
    nominal_candidate_certified = False
    active_conditions = []
    for condition in CONDITIONS:
        tasks = task_frames[condition].copy()
        sensor = diagnose_sensor_state(_sensor_inputs(condition))
        candidate = tasks["raw_task_retained"] & tasks["task_id"].isin(
            nominal_retained
        )
        if sensor["refusal_required"]:
            candidate[:] = False
        tasks["candidate_retained_after_safety_rules"] = candidate
        tasks["candidate_failure"] = candidate & tasks["task_failure"]
        accepted = int(candidate.sum())
        failures = int(tasks["candidate_failure"].sum())
        certificate = BinomialCertificate(
            failures,
            accepted,
            TARGET_TASK_RISK,
            delta_condition,
        ).as_dict()
        if condition == "nominal":
            nominal_candidate_certified = bool(certificate["certified"])
        policy_active = bool(
            certificate["certified"]
            and not sensor["refusal_required"]
            and (condition == "nominal" or nominal_candidate_certified)
        )
        tasks["policy_active"] = policy_active
        tasks["operationally_retained"] = candidate if policy_active else False
        tasks["sensor_state"] = sensor["primary_sensor_state"]
        calibrated_tasks.append(tasks)
        if policy_active:
            active_conditions.append(condition)
        certificates.append(
            {
                "condition": condition,
                "sensor_state": sensor["primary_sensor_state"],
                "sensor_refusal_required": sensor["refusal_required"],
                "policy_active": policy_active,
                "raw_retained_tasks": int(tasks["raw_task_retained"].sum()),
                "raw_task_retention": float(tasks["raw_task_retained"].mean()),
                "candidate_retained_tasks": accepted,
                "candidate_task_retention": accepted / len(tasks),
                "mean_interval_half_width": float(
                    tasks["mean_interval_half_width"].dropna().mean()
                ),
                "operational_safe_retention": (
                    accepted / len(tasks) if policy_active else 0.0
                ),
                **certificate,
            }
        )

    evaluation_tasks = pd.DataFrame()
    evaluation_blocks = pd.DataFrame()
    evaluation_consumed = bool(active_conditions)
    if evaluation_consumed:
        evaluation_episodes, evaluation_exclusions, _ = _extract_episode_rows(
            cache_root,
            registry,
            role_tasks["locked_evaluation"],
            tuple(active_conditions),
            force_scale,
        )
        evaluated_blocks = _aggregate_blocks(evaluation_episodes)
        evaluation_task_frames = {}
        evaluation_block_frames = {}
        for condition in active_conditions:
            condition_blocks = evaluated_blocks.loc[
                evaluated_blocks["condition"].eq(condition)
            ].reset_index(drop=True)
            task_frame, block_frame = _task_decisions(
                condition_blocks,
                full_model,
                conformal_quantile,
                overload_threshold,
                role_tasks["locked_evaluation"],
            )
            evaluation_task_frames[condition] = task_frame
            evaluation_block_frames[condition] = block_frame
        nominal_eval_retained = set(
            evaluation_task_frames["nominal"].loc[
                evaluation_task_frames["nominal"]["raw_task_retained"], "task_id"
            ]
        )
        task_outputs = []
        block_outputs = []
        for condition in active_conditions:
            tasks = evaluation_task_frames[condition].copy()
            tasks["operationally_retained"] = tasks["raw_task_retained"] & tasks[
                "task_id"
            ].isin(nominal_eval_retained)
            tasks["operational_failure"] = tasks["operationally_retained"] & tasks[
                "task_failure"
            ]
            task_outputs.append(tasks)
            block_outputs.append(evaluation_block_frames[condition])
        evaluation_tasks = pd.concat(task_outputs, ignore_index=True)
        evaluation_blocks = pd.concat(block_outputs, ignore_index=True)
    else:
        evaluation_exclusions = pd.DataFrame()

    all_exclusions = pd.concat(
        (fit_exclusions, interval_exclusions, policy_exclusions, evaluation_exclusions),
        ignore_index=True,
    )
    fit_prediction_baseline, _ = baseline_model.predict(fit_blocks)
    fit_prediction_full, _ = full_model.predict(fit_blocks)
    fit_summary = {
        "fit_tasks": len(role_tasks["fit"]),
        "fit_blocks": len(fit_blocks),
        "fit_eligible_episodes": len(fit_episodes),
        "overload_threshold_fit_target_q75": overload_threshold,
        "force_channel_scale": force_scale.tolist(),
        "baseline_feature_count": len(baseline_columns),
        "full_feature_count": len(baseline_columns) + len(force_columns),
        "ridge_penalty": RIDGE_PENALTY,
        "fit_baseline_rmse": float(
            np.sqrt(np.mean((fit_blocks["target"] - fit_prediction_baseline) ** 2))
        ),
        "fit_full_rmse": float(
            np.sqrt(np.mean((fit_blocks["target"] - fit_prediction_full) ** 2))
        ),
        "interval_calibration_tasks": len(interval_tasks),
        "conformal_miscoverage": INTERVAL_MIS_COVERAGE,
        "conformal_rank": conformal_rank,
        "conformal_quantile": conformal_quantile,
    }
    return {
        "roles_manifest": roles_manifest,
        "fit_summary": fit_summary,
        "signal_value": signal_value,
        "interval_tasks": interval_tasks,
        "policy_tasks": pd.concat(calibrated_tasks, ignore_index=True),
        "policy_blocks": pd.concat(block_frames.values(), ignore_index=True),
        "condition_certificates": pd.DataFrame(certificates),
        "structural_exclusions": all_exclusions,
        "evaluation_consumed": evaluation_consumed,
        "active_conditions": active_conditions,
        "evaluation_tasks": evaluation_tasks,
        "evaluation_blocks": evaluation_blocks,
    }


def grouped_coverage(policy_blocks: pd.DataFrame) -> dict[str, object]:
    """Summarize nominal policy-calibration coverage by block and by task."""
    nominal = policy_blocks.loc[policy_blocks["condition"].eq("nominal")]
    if nominal.empty or nominal["task_user_block_id"].duplicated().any():
        raise ValueError("nominal coverage needs one row per task-user block")
    covered = nominal["target"].between(nominal["interval_lower"], nominal["interval_upper"])
    tasks_covered = covered.groupby(nominal["task_id"]).all()
    return {
        "condition": "nominal",
        "blocks": {"covered": int(covered.sum()), "total": len(covered)},
        "tasks": {"covered": int(tasks_covered.sum()), "total": len(tasks_covered)},
    }


def write_rh20t_result(
    cache_root: Path,
    roles_csv: Path,
    roles_manifest_path: Path,
    output: Path,
) -> dict[str, object]:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"immutable result already exists: {output}")
    result = run_rh20t_analysis(cache_root, roles_csv, roles_manifest_path)
    output.mkdir(parents=True)
    paths = {
        "fit_summary.json": output / "fit_summary.json",
        "grouped_coverage.json": output / "grouped_coverage.json",
        "development_signal_value.json": output / "development_signal_value.json",
        "interval_calibration_tasks.csv": output / "interval_calibration_tasks.csv",
        "policy_calibration_tasks.csv": output / "policy_calibration_tasks.csv",
        "policy_calibration_blocks.csv": output / "policy_calibration_blocks.csv",
        "condition_certificates.csv": output / "condition_certificates.csv",
        "structural_exclusions.csv": output / "structural_exclusions.csv",
    }
    paths["fit_summary.json"].write_text(
        json.dumps(result["fit_summary"], indent=2, sort_keys=True), encoding="utf-8"
    )
    paths["grouped_coverage.json"].write_text(
        json.dumps(grouped_coverage(result["policy_blocks"]), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    paths["development_signal_value.json"].write_text(
        json.dumps(result["signal_value"], indent=2, sort_keys=True), encoding="utf-8"
    )
    result["interval_tasks"].to_csv(paths["interval_calibration_tasks.csv"], index=False)
    result["policy_tasks"].to_csv(paths["policy_calibration_tasks.csv"], index=False)
    result["policy_blocks"].to_csv(paths["policy_calibration_blocks.csv"], index=False)
    result["condition_certificates"].to_csv(paths["condition_certificates.csv"], index=False)
    result["structural_exclusions"].to_csv(paths["structural_exclusions.csv"], index=False)
    if result["evaluation_consumed"]:
        paths["locked_evaluation_tasks.csv"] = output / "locked_evaluation_tasks.csv"
        paths["locked_evaluation_blocks.csv"] = output / "locked_evaluation_blocks.csv"
        result["evaluation_tasks"].to_csv(paths["locked_evaluation_tasks.csv"], index=False)
        result["evaluation_blocks"].to_csv(paths["locked_evaluation_blocks.csv"], index=False)
    manifest = {
        "protocol_id": "FARC-R5-RH20T-CFG1-OPERATIONAL-LOAD-V1",
        "source_archive_sha256": ARCHIVE_SHA256,
        "roles_csv_sha256": result["roles_manifest"]["roles_csv_sha256"],
        "registered_conditions": list(CONDITIONS),
        "target_task_risk": TARGET_TASK_RISK,
        "family_delta": FAMILY_DELTA,
        "condition_delta_bonferroni": FAMILY_DELTA / len(CONDITIONS),
        "evaluation_consumed": result["evaluation_consumed"],
        "active_conditions": result["active_conditions"],
        "files": {name: _sha256(path) for name, path in paths.items()},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest

