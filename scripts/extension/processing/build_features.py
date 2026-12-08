#!/usr/bin/env python3
"""Build leakage-audited, physical-unit feature tables for three domains."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd
import pywt
from scipy.io import loadmat
from scipy.stats import kurtosis, spearmanr


HERE = Path(__file__).resolve().parent
EXTENSION_ROOT = repository_root() / "scripts" / "extension"
DEFAULT_OUTPUT = repository_root() / "outputs" / "integrated" / "processing"
PARAMETER_CODE = EXTENSION_ROOT / "parameters" / "load_parameters.py"

IDENTITY_COLUMNS = ["domain", "dataset_id", "unit_id", "record_id", "role", "sensor_state", "outcome"]
FORBIDDEN_FEATURE_TOKENS = ("outcome", "target", "failure", "terminal", "remaining", "rul", "wear")


def load_parameter_module():
    spec = importlib.util.spec_from_file_location("integrated_parameter_registry_processing", PARAMETER_CODE)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError(f"cannot load {PARAMETER_CODE}")
    sys.modules["integrated_parameter_registry_processing"] = module
    spec.loader.exec_module(module)
    return module


PARAMETERS = load_parameter_module()
DEFAULT_PARAMETERS = PARAMETERS.DEFAULT_REGISTRY


def resolve_processing_parameters(path: str | Path = DEFAULT_PARAMETERS):
    registry = PARAMETERS.load_registry(path)
    return registry, registry.for_consumer("processing")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_sha256(paths: list[Path], root: Path) -> str:
    """Hash a relative-path/size inventory without claiming content identity."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        digest.update(f"{relative}\t{path.stat().st_size}\n".encode("utf-8"))
    return digest.hexdigest()


def feature_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    return sorted(name for name in frame.columns if name.startswith(prefix))


def add_measurement_quality(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive pre-outcome validity, alignment, and modality reliability fields."""
    output = frame.copy()
    anchor = feature_columns(output, "anchor__")
    enhancement = feature_columns(output, "enhancement__")
    if not anchor or not enhancement:
        return output
    anchor_values = output[anchor].to_numpy(float)
    enhancement_values = output[enhancement].to_numpy(float)
    anchor_valid = np.isfinite(anchor_values).mean(axis=1)
    enhancement_valid = np.isfinite(enhancement_values).mean(axis=1)
    output["quality_anchor"] = anchor_valid
    output["quality_enhancement"] = enhancement_valid
    output["synchronization_quality"] = np.where(
        (anchor_valid == 1.0) & (enhancement_valid == 1.0), 1.0, 0.0
    )
    output["modality_reliability_anchor"] = anchor_valid
    output["modality_reliability_enhancement"] = enhancement_valid * output["synchronization_quality"]
    output["quality_status"] = np.where(
        output[["quality_anchor", "quality_enhancement", "synchronization_quality"]].min(axis=1) >= 1.0,
        "MEASURED_PRE_OUTCOME",
        "QUALITY_UNRESOLVED",
    )
    return output


def validate_domain_frame(frame: pd.DataFrame, domain: str) -> dict:
    missing = set(IDENTITY_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{domain}: missing contract columns {sorted(missing)}")
    if frame.empty or frame["unit_id"].isna().any() or frame["record_id"].duplicated().any():
        raise ValueError(f"{domain}: empty table, missing unit, or duplicate record key")
    if not frame["domain"].eq(domain).all():
        raise ValueError(f"{domain}: domain column mismatch")
    if not frame["outcome"].isin([0, 1]).all():
        raise ValueError(f"{domain}: outcome must be binary")
    anchor = feature_columns(frame, "anchor__")
    enhancement = feature_columns(frame, "enhancement__")
    if not anchor or not enhancement:
        raise ValueError(f"{domain}: both feature blocks are required")
    model_features = anchor + enhancement
    if any(any(token in name.lower() for token in FORBIDDEN_FEATURE_TOKENS) for name in model_features):
        raise ValueError(f"{domain}: outcome-like model feature name")
    values = frame[model_features].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{domain}: nonfinite model feature")
    return {
        "rows": int(len(frame)),
        "physical_units": int(frame["unit_id"].nunique()),
        "positive_units": int(frame.groupby("unit_id", sort=False)["outcome"].max().sum()),
        "anchor_features": anchor,
        "enhancement_features": enhancement,
        "mechanism_measurements": [],
    }


def paderborn_features(processing_root: Path) -> tuple[pd.DataFrame, dict]:
    development_path = processing_root / "development.csv"
    calibration_input_path = processing_root / "policy_calibration_inputs.csv"
    calibration_outcome_path = processing_root / "sealed" / "policy_calibration_outcomes.csv"
    development = pd.read_csv(development_path)
    calibration = pd.read_csv(calibration_input_path).merge(
        pd.read_csv(calibration_outcome_path), on="bearing_id", how="inner", validate="one_to_one"
    )
    development["source_role"] = "prior_development"
    calibration["source_role"] = "prior_policy_calibration_exposed"
    data = pd.concat([development, calibration], ignore_index=True, sort=False)
    if data["bearing_id"].duplicated().any() or len(data) != 32:
        raise ValueError("bearing: expected 32 distinct physical bearings")

    current = sorted(name for name in data if "phase_current" in name)
    vibration = sorted(name for name in data if "vibration" in name)
    output = pd.DataFrame(
        {
            "domain": "bearing",
            "dataset_id": "PADERBORN_AUDITED_REUSE",
            "unit_id": "bearing:" + data["bearing_id"].astype(str),
            "record_id": "bearing:" + data["bearing_id"].astype(str),
            "role": "exploratory_grouped_validation",
            "source_role": data["source_role"],
            "sensor_state": "registered",
            "outcome": data["outcome_damaged"].astype(int),
        }
    )
    output = pd.concat(
        [
            output,
            data[current].rename(columns={name: f"anchor__{name}" for name in current}),
            data[vibration].rename(columns={name: f"enhancement__{name}" for name in vibration}),
        ],
        axis=1,
    )
    evidence = {
        "source_hashes": {
            str(development_path.name): sha256(development_path),
            str(calibration_input_path.name): sha256(calibration_input_path),
            str(calibration_outcome_path.name): sha256(calibration_outcome_path),
        },
        "outcome_definition": "official Paderborn bearing ontology: damaged versus healthy",
        "anchor_definition": "synchronized phase-current summaries across four operating conditions",
        "enhancement_definition": "synchronized vibration summaries from the same bearing recordings",
        "statistical_unit": "physical bearing",
        "evidence_reuse": "REUSE_WITH_DELTA_AUDIT",
    }
    return output, evidence


def _cycle_slope(group: pd.DataFrame, column: str) -> float:
    values = group[["cycle_index", column]].dropna()
    if len(values) < 2:
        return 0.0
    return float(np.polyfit(values["cycle_index"], values[column], 1)[0])


def battery_features(
    package_root: Path,
    cohort: str = "mit_severson",
    parameters: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if parameters is None:
        _, parameters = resolve_processing_parameters()
    early_start = parameters["processing.battery_early_cycle_start"]
    early_end = parameters["processing.battery_early_cycle_end"]
    minimum_early = parameters["processing.battery_min_valid_early_cycles"]
    target_cycle = parameters["processing.battery_target_cycle"]
    outcome_threshold = parameters["processing.battery_capacity_failure_threshold"]
    cycle_path = package_root / "data" / "04_cycle_targets_features.csv"
    columns = [
        "cohort",
        "cell_id",
        "cycle_index",
        "capacity_ratio",
        "valid_capacity",
        "voltage_mean",
        "voltage_std",
        "current_mean",
        "current_std",
        "temperature_mean",
        "temperature_std",
        "internal_resistance_mean",
        "internal_resistance_std",
    ]
    cycles = pd.read_csv(cycle_path, usecols=columns)
    cohort_rows = cycles.loc[cycles["cohort"].eq(cohort)].copy()
    cohort_rows["cell_id"] = cohort_rows["cell_id"].astype(str)
    early = cohort_rows.loc[
        cohort_rows["cycle_index"].between(early_start, early_end) & cohort_rows["valid_capacity"]
    ].copy()
    future = cohort_rows.loc[
        cohort_rows["cycle_index"].eq(target_cycle), ["cell_id", "capacity_ratio"]
    ].dropna()

    rows: list[dict[str, object]] = []
    refused: list[dict[str, object]] = []
    enhancement_columns = [
        "voltage_mean",
        "voltage_std",
        "current_mean",
        "current_std",
        "temperature_mean",
        "temperature_std",
        "internal_resistance_mean",
        "internal_resistance_std",
    ]
    for cell_id in sorted(cohort_rows["cell_id"].astype(str).unique()):
        part = early.loc[early["cell_id"].astype(str).eq(cell_id)].copy()
        key = f"battery:{cohort}:{cell_id}"
        target = future.loc[future["cell_id"].eq(cell_id), "capacity_ratio"]
        reason = "registered"
        if part["cycle_index"].nunique() < minimum_early:
            reason = f"fewer_than_{minimum_early}_valid_early_cycles"
        elif len(target) != 1:
            reason = f"cycle_{target_cycle}_outcome_unobserved"
        elif not np.isfinite(part[["capacity_ratio"] + enhancement_columns].to_numpy(dtype=float)).all():
            reason = "nonfinite_required_measurement"
        if reason != "registered":
            refused.append(
                {
                    "domain": "battery",
                    "dataset_id": f"BATTERY_REUSE_{cohort.upper()}",
                    "unit_id": key,
                    "record_id": key,
                    "role": "exploratory_outcome_unavailable",
                    "sensor_state": reason,
                }
            )
            continue
        capacity = part.sort_values("cycle_index")["capacity_ratio"]
        row: dict[str, object] = {
            "domain": "battery",
            "dataset_id": f"BATTERY_REUSE_{cohort.upper()}",
            "unit_id": key,
            "record_id": key,
            "role": "exploratory_grouped_validation",
            "sensor_state": "registered",
            "outcome": int(float(target.iloc[0]) <= outcome_threshold),
            f"anchor__capacity_ratio_mean_cycles_{early_start}_{early_end}": float(capacity.mean()),
            f"anchor__capacity_ratio_std_cycles_{early_start}_{early_end}": float(capacity.std(ddof=1)),
            f"anchor__capacity_ratio_min_cycles_{early_start}_{early_end}": float(capacity.min()),
            f"anchor__capacity_ratio_last_cycle_{early_end}": float(capacity.iloc[-1]),
            f"anchor__capacity_ratio_slope_cycles_{early_start}_{early_end}": _cycle_slope(part, "capacity_ratio"),
        }
        for name in enhancement_columns:
            row[f"enhancement__{name}_mean_cycles_{early_start}_{early_end}"] = float(part[name].mean())
            row[f"enhancement__{name}_slope_cycles_{early_start}_{early_end}"] = _cycle_slope(part, name)
        rows.append(row)
    output = pd.DataFrame(rows)
    refusal = pd.DataFrame(refused)
    evidence = {
        "source_hashes": {cycle_path.name: sha256(cycle_path)},
        "outcome_definition": f"measured capacity ratio at cycle {target_cycle} <= {outcome_threshold}",
        "anchor_definition": f"capacity-ratio history from cycles {early_start}-{early_end}",
        "enhancement_definition": "voltage, current, temperature, and internal-resistance summaries from the same cycles",
        "statistical_unit": "physical cell",
        "nested_observations": f"cycles {early_start}-{early_end}; cycle {target_cycle} is outcome only",
        "evidence_reuse": "REUSE_WITH_DELTA_AUDIT",
    }
    return output, refusal, evidence


def cnc14_features(path: Path, parameters: dict | None = None) -> tuple[pd.DataFrame, dict]:
    if parameters is None:
        _, parameters = resolve_processing_parameters()
    sensor_column_limit = parameters["processing.cnc_sensor_column_limit"]
    outcome_threshold = parameters["processing.cnc_remaining_life_threshold"]
    data = pd.read_csv(path, sep=";", header=1, dtype=str)
    if "TollIndex" not in data or "CycleToFailureNormalized" not in data:
        raise ValueError("milling: documented tool and lifetime fields are absent")
    sensor_names = list(data.columns[:sensor_column_limit])
    current = [name for name in sensor_names if name.startswith("Current")]
    vibration = [name for name in sensor_names if name.startswith("Accelerometer")]
    if not current or not vibration:
        raise ValueError("milling: current/vibration blocks are absent")
    sensor = data[current + vibration].apply(pd.to_numeric, errors="raise")
    remaining = pd.to_numeric(data["CycleToFailureNormalized"].str.replace(",", ".", regex=False), errors="raise")
    output = pd.DataFrame(
        {
            "domain": "milling",
            "dataset_id": "CNC14",
            "unit_id": "tool:" + data["TollIndex"].astype(int).astype(str),
            "record_id": "milling:" + data["FileName"].astype(str),
            "role": "exploratory_grouped_validation",
            "sensor_state": "registered",
            "outcome": (remaining <= outcome_threshold).astype(int),
        }
    )
    output = pd.concat(
        [
            output,
            sensor[current].rename(columns={name: f"anchor__{index:03d}" for index, name in enumerate(current)}),
            sensor[vibration].rename(columns={name: f"enhancement__{index:03d}" for index, name in enumerate(vibration)}),
        ],
        axis=1,
    )
    if output["unit_id"].nunique() != 14:
        raise ValueError("milling: physical tool count differs from documented 14")
    evidence = {
        "source_hashes": {path.name: sha256(path)},
        "outcome_definition": f"published normalized cycles-to-failure <= {outcome_threshold}",
        "anchor_definition": "published synchronized current summaries",
        "enhancement_definition": "published synchronized accelerometer summaries",
        "statistical_unit": "physical milling tool; cycles are nested",
        "mechanism_claim": "none: no measured wear-particle or flank-wear mechanism variable is used",
        "feature_source_map": {
            **{f"anchor__{index:03d}": name for index, name in enumerate(current)},
            **{f"enhancement__{index:03d}": name for index, name in enumerate(vibration)},
        },
        "evidence_reuse": "REUSE_WITH_DELTA_AUDIT",
    }
    return output, evidence


def wavelet_signal_features(
    values: np.ndarray,
    prefix: str,
    parameters: dict | None = None,
) -> dict[str, float]:
    if parameters is None:
        _, parameters = resolve_processing_parameters()
    minimum_samples = parameters["processing.waveform_min_samples"]
    wavelet = parameters["processing.wavelet_family"]
    maximum_level = parameters["processing.wavelet_max_level"]
    signal = np.asarray(values, dtype=float).ravel()
    if signal.size < minimum_samples or not np.isfinite(signal).all():
        raise ValueError(f"invalid waveform for {prefix}")
    rms = float(np.sqrt(np.mean(np.square(signal))))
    coefficients = pywt.wavedec(
        signal,
        wavelet,
        level=min(maximum_level, pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)),
    )
    energies = np.asarray([np.sum(np.square(part)) for part in coefficients], dtype=float)
    energies /= max(float(energies.sum()), 1e-12)
    output = {
        f"{prefix}__rms": rms,
        f"{prefix}__std": float(signal.std(ddof=1)),
        f"{prefix}__kurtosis": float(kurtosis(signal, fisher=True, bias=False)),
        f"{prefix}__peak_to_rms": float(np.max(np.abs(signal)) / max(rms, 1e-12)),
    }
    output.update({f"{prefix}__relative_wavelet_energy_{index}": float(value) for index, value in enumerate(energies)})
    return output


def nasa_mill_features(path: Path, parameters: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if parameters is None:
        _, parameters = resolve_processing_parameters()
    wear_threshold = parameters["processing.nasa_wear_threshold_mm"]
    records = np.asarray(loadmat(path, squeeze_me=True, struct_as_record=False)["mill"]).ravel()
    rows: list[dict[str, object]] = []
    refused: list[dict[str, object]] = []
    signal_fields = ("vib_table", "vib_spindle", "AE_table", "AE_spindle")
    for record in records:
        case = int(record.case)
        run = int(record.run)
        key = f"nasa_mill:case{case:02d}:run{run:03d}"
        wear = np.asarray(record.VB, dtype=float).ravel()
        reason = "registered"
        if wear.size != 1 or not np.isfinite(wear[0]):
            reason = "flank_wear_not_measured_after_run"
        signals = {name: np.asarray(getattr(record, name), dtype=float).ravel() for name in signal_fields}
        lengths = {len(values) for values in signals.values()}
        if len(lengths) != 1:
            reason = "synchronized_channel_length_mismatch"
        elif not all(np.isfinite(values).all() for values in signals.values()):
            reason = "nonfinite_waveform"
        if reason != "registered":
            refused.append(
                {
                    "domain": "milling_acoustic_vibration",
                    "dataset_id": "NASA_MILL",
                    "unit_id": f"nasa_mill:case{case:02d}",
                    "record_id": key,
                    "role": "auxiliary_wavelet_fusion",
                    "sensor_state": reason,
                }
            )
            continue
        row: dict[str, object] = {
            "domain": "milling_acoustic_vibration",
            "dataset_id": "NASA_MILL",
            "unit_id": f"nasa_mill:case{case:02d}",
            "record_id": key,
            "role": "auxiliary_grouped_wavelet_fusion",
            "sensor_state": "registered",
            "outcome": int(float(wear[0]) >= wear_threshold),
        }
        for name in ("vib_table", "vib_spindle"):
            row.update(wavelet_signal_features(signals[name], f"anchor__{name}", parameters))
        for name in ("AE_table", "AE_spindle"):
            row.update(wavelet_signal_features(signals[name], f"enhancement__{name.lower()}", parameters))
        rows.append(row)
    output = pd.DataFrame(rows)
    refusal = pd.DataFrame(refused)
    evidence = {
        "source_hashes": {path.name: sha256(path)},
        "outcome_definition": f"measured post-run flank wear VB >= {wear_threshold} mm",
        "anchor_definition": "synchronized table and spindle vibration waveforms",
        "enhancement_definition": "synchronized table and spindle acoustic-emission waveforms",
        "representation": "db4 relative wavelet-scale energies plus time-domain summaries",
        "statistical_unit": "experimental case/tool setting; runs are nested",
        "measured_wear_variable": "VB in millimeters is outcome only and never a feature",
        "role_boundary": "auxiliary grouped exploration; 16 cases do not constitute external confirmation",
        "evidence_reuse": "REUSE_WITH_DELTA_AUDIT",
    }
    return output, refusal, evidence


def xjtu_trajectory_features(package_root: Path, parameters: dict | None = None) -> tuple[pd.DataFrame, dict]:
    if parameters is None:
        _, parameters = resolve_processing_parameters()
    stride = parameters["processing.xjtu_stride"]
    terminal_fraction = parameters["processing.xjtu_terminal_fraction"]
    feature_path = package_root / "minute_features.csv"
    contract_path = package_root / "feature_contract.json"
    manifest_path = package_root / "package_manifest.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    package_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hash = package_manifest["output_sha256"]["minute_features.csv"]
    if sha256(feature_path) != expected_hash:
        raise ValueError("XJTU-SY reusable feature table hash differs from its package manifest")
    if contract.get("independent_unit") != "bearing_id" or contract.get("axes") != ["horizontal", "vertical"]:
        raise ValueError("XJTU-SY physical-unit or synchronized-axis contract changed")

    axis_features = list(contract["axis_features"])
    columns = ["record_key", "bearing_id", "record_index"] + [
        f"{axis}_{feature}" for axis in ("horizontal", "vertical") for feature in axis_features
    ]
    data = pd.read_csv(feature_path, usecols=columns)
    if len(data) != int(contract["record_count"]) or data["record_key"].duplicated().any():
        raise ValueError("XJTU-SY record count or primary-key contract changed")
    lifetime = data.groupby("bearing_id", sort=False)["record_index"].transform("max")
    selected = ((data["record_index"] - 1) % stride == 0) | data["record_index"].eq(lifetime)
    sampled = data.loc[selected].copy()
    sampled_lifetime = lifetime.loc[selected].to_numpy(dtype=int)
    outcome = sampled["record_index"].to_numpy(dtype=int) > terminal_fraction * sampled_lifetime
    output = pd.DataFrame(
        {
            "domain": "bearing_xjtu_trajectory",
            "dataset_id": "XJTU_SY_AUDITED_REUSE",
            "unit_id": "xjtu_bearing:" + sampled["bearing_id"].astype(str),
            "record_id": "xjtu:" + sampled["record_key"].astype(str),
            "role": "auxiliary_grouped_life_stage_robustness",
            "sensor_state": "registered",
            "outcome": outcome.astype(int),
        }
    )
    output = pd.concat(
        [
            output.reset_index(drop=True),
            sampled[[f"horizontal_{name}" for name in axis_features]]
            .rename(columns={f"horizontal_{name}": f"anchor__horizontal_{name}" for name in axis_features})
            .reset_index(drop=True),
            sampled[[f"vertical_{name}" for name in axis_features]]
            .rename(columns={f"vertical_{name}": f"enhancement__vertical_{name}" for name in axis_features})
            .reset_index(drop=True),
        ],
        axis=1,
    )
    if output["unit_id"].nunique() != 15 or not output.groupby("unit_id")["outcome"].nunique().eq(2).all():
        raise ValueError("XJTU-SY subsample must retain 15 trajectories and both life stages per bearing")
    evidence = {
        "source_hashes": {
            feature_path.name: expected_hash,
            contract_path.name: sha256(contract_path),
            manifest_path.name: sha256(manifest_path),
        },
        "outcome_definition": f"retrospective current-record classification: record lies after {terminal_fraction:.0%} of its bearing lifetime",
        "anchor_definition": "horizontal-axis vibration summaries at the current recording",
        "enhancement_definition": "synchronized vertical-axis vibration summaries at the same recording",
        "statistical_unit": "physical bearing; minute recordings are nested",
        "subsampling": f"record 1 and every {stride}th minute thereafter, plus the terminal record",
        "future_information_boundary": "lifetime is used only to construct the retrospective outcome and is absent from model features",
        "role_boundary": "auxiliary trajectory robustness; vibration-only data do not estimate current-versus-vibration value or a physical wear mechanism",
        "evidence_reuse": "REUSE_WITH_DELTA_AUDIT",
    }
    return output, evidence


def phm2010_record_features(path: Path, parameters: dict | None = None) -> dict[str, float]:
    if parameters is None:
        _, parameters = resolve_processing_parameters()
    minimum_samples = parameters["processing.waveform_min_samples"]
    if pd.read_csv(path, header=None, nrows=1).shape[1] != 7:
        raise ValueError(f"PHM2010 seven-channel contract changed: {path.name}")
    signals = pd.read_csv(
        path,
        header=None,
        usecols=[3, 4, 5, 6],
        dtype=np.float32,
    ).to_numpy(dtype=float)
    if signals.shape[0] < minimum_samples or signals.shape[1] != 4 or not np.isfinite(signals).all():
        raise ValueError(f"PHM2010 invalid synchronized record: {path.name}")
    row: dict[str, float] = {}
    vibration_rms = []
    for index, axis in enumerate(("x", "y", "z")):
        features = wavelet_signal_features(signals[:, index], f"anchor__vibration_{axis}", parameters)
        vibration_rms.append(features[f"anchor__vibration_{axis}__rms"])
        row.update(features)
    row["anchor__vibration_rms_mean"] = float(np.mean(vibration_rms))
    row.update(wavelet_signal_features(signals[:, 3], "enhancement__acoustic_emission", parameters))
    return row


def phm2010_trajectory_features(dataset_root: Path, parameters: dict | None = None) -> tuple[pd.DataFrame, dict]:
    if parameters is None:
        _, parameters = resolve_processing_parameters()
    rows: list[dict[str, object]] = []
    wear_hashes: dict[str, str] = {}
    signal_paths: list[Path] = []
    for cutter in (1, 4, 6):
        wear_path = dataset_root / f"c{cutter}" / f"c{cutter}_wear.csv"
        wear = pd.read_csv(wear_path)
        expected_columns = ["cut", "flute_1", "flute_2", "flute_3"]
        if list(wear.columns) != expected_columns or len(wear) != 315:
            raise ValueError(f"PHM2010 cutter c{cutter}: wear-table contract changed")
        if not np.array_equal(wear["cut"].to_numpy(int), np.arange(1, 316)):
            raise ValueError(f"PHM2010 cutter c{cutter}: cut sequence is incomplete")
        wear_values = wear[["flute_1", "flute_2", "flute_3"]].to_numpy(float)
        if not np.isfinite(wear_values).all():
            raise ValueError(f"PHM2010 cutter c{cutter}: nonfinite measured wear")
        wear_hashes[wear_path.relative_to(dataset_root).as_posix()] = sha256(wear_path)
        for cut, flute_wear in zip(wear["cut"].to_numpy(int), wear_values):
            signal_path = dataset_root / f"c{cutter}" / f"c{cutter}" / f"c_{cutter}_{cut:03d}.csv"
            if not signal_path.is_file():
                raise FileNotFoundError(f"PHM2010 synchronized record is absent: {signal_path}")
            signal_paths.append(signal_path)
            row: dict[str, object] = {
                "domain": "milling_phm2010_trajectory",
                "dataset_id": "PHM2010",
                "unit_id": f"phm2010:c{cutter}",
                "record_id": f"phm2010:c{cutter}:cut{cut:03d}",
                "role": "auxiliary_measured_wear_trajectory_development",
                "sensor_state": "registered",
                "cut_index": int(cut),
                "measured_mean_flank_wear_um": float(np.mean(flute_wear)),
                "measured_max_flank_wear_um": float(np.max(flute_wear)),
            }
            row.update(phm2010_record_features(signal_path, parameters))
            rows.append(row)
    output = pd.DataFrame(rows)
    if len(output) != 945 or output["unit_id"].nunique() != 3 or output["record_id"].duplicated().any():
        raise ValueError("PHM2010 must retain 945 cuts nested in three physical cutters")
    model_features = feature_columns(output, "anchor__") + feature_columns(output, "enhancement__")
    if not np.isfinite(output[model_features].to_numpy(float)).all():
        raise ValueError("PHM2010 contains nonfinite synchronized signal features")
    associations = []
    for unit_id, part in output.groupby("unit_id", sort=True):
        for feature in ("anchor__vibration_rms_mean", "enhancement__acoustic_emission__rms"):
            coefficient, _ = spearmanr(part[feature].to_numpy(float), part["measured_mean_flank_wear_um"].to_numpy(float))
            associations.append({"unit_id": unit_id, "feature": feature, "spearman_rho": float(coefficient)})
    evidence = {
        "source_hashes": wear_hashes,
        "raw_signal_inventory_sha256": inventory_sha256(signal_paths, dataset_root),
        "raw_signal_inventory_boundary": "relative path and byte size; not a per-file content hash",
        "executed_role": "synchronized vibration-acoustic-emission trajectory development against measured flank wear",
        "physical_units": 3,
        "nested_cuts": 945,
        "channel_contract": "columns 4-6 are three-axis vibration and column 7 is acoustic emission in the established PHM2010 ordering",
        "measured_wear_definition": "mean and maximum of three measured flute flank-wear values in micrometers",
        "prespecified_associations": associations,
        "role_boundary": "development only; three cutters cannot support independent validation or the cross-domain heterogeneity denominator",
        "evidence_reuse": "REUSE_WITH_DELTA_AUDIT",
    }
    return output, evidence


def hairlab_ood_audit(package_root: Path, parameters: dict | None = None) -> tuple[pd.DataFrame, dict]:
    if parameters is None:
        _, parameters = resolve_processing_parameters()
    early_start = parameters["processing.battery_early_cycle_start"]
    early_end = parameters["processing.battery_early_cycle_end"]
    cycle_path = package_root / "data" / "04_cycle_targets_features.csv"
    columns = ["cohort", "cell_id", "cycle_index", "temperature_mean", "internal_resistance_mean"]
    cycles = pd.read_csv(cycle_path, usecols=columns)
    early = cycles.loc[
        cycles["cohort"].eq("hairlab") & cycles["cycle_index"].between(early_start, early_end)
    ].copy()
    rows = []
    for cell_id, part in early.groupby("cell_id", sort=True):
        missing_temperature = bool(part["temperature_mean"].isna().all())
        missing_resistance = bool(part["internal_resistance_mean"].isna().all())
        state = (
            "required_temperature_and_internal_resistance_absent"
            if missing_temperature and missing_resistance
            else "unexpectedly_registered"
        )
        rows.append(
            {
                "domain": "battery",
                "dataset_id": "BATTERY_REUSE_HAIRLAB",
                "unit_id": f"battery:hairlab:{cell_id}",
                "record_id": f"battery:hairlab:{cell_id}",
                "role": "ood_acquisition_schema_test",
                "sensor_state": state,
                "action": "REFUSE",
                "refusal_cost_applies": True,
            }
        )
    output = pd.DataFrame(rows)
    if len(output) != 77 or not output["sensor_state"].eq("required_temperature_and_internal_resistance_absent").all():
        raise ValueError("HAIRLAB acquisition-schema OOD contract changed")
    evidence = {
        "source_hashes": {cycle_path.name: sha256(cycle_path)},
        "physical_units": 77,
        "executed_role": "new-input acquisition-schema OOD refusal",
        "result": "all 77 cells lack the MIT-required temperature and internal-resistance fields",
    }
    return output, evidence


def synthetic_frames(parameters: dict | None = None) -> dict[str, pd.DataFrame]:
    if parameters is None:
        _, parameters = resolve_processing_parameters()
    rng = np.random.default_rng(parameters["processing.smoke_seed"])
    frames: dict[str, pd.DataFrame] = {}
    for domain, units, nested in (("bearing", 18, 1), ("battery", 30, 1), ("milling", 12, 5)):
        rows = []
        for unit in range(units):
            latent = rng.normal()
            outcome = int(latent + rng.normal(scale=parameters["processing.smoke_outcome_noise"]) > 0)
            for record in range(nested):
                rows.append(
                    {
                        "domain": domain,
                        "dataset_id": f"SYNTHETIC_{domain.upper()}",
                        "unit_id": f"{domain}:{unit:03d}",
                        "record_id": f"{domain}:{unit:03d}:{record:03d}",
                        "role": "diagnostic_smoke",
                        "sensor_state": "registered",
                        "outcome": outcome,
                        "anchor__signal": latent + rng.normal(scale=parameters["processing.smoke_anchor_noise"]),
                        "enhancement__signal": latent + rng.normal(scale=parameters["processing.smoke_enhancement_noise"]),
                    }
                )
        frames[domain] = add_measurement_quality(pd.DataFrame(rows))
    return frames


def build(args: argparse.Namespace) -> dict:
    registry, parameters = resolve_processing_parameters(getattr(args, "parameters", DEFAULT_PARAMETERS))
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    source_evidence: dict[str, dict] = {}
    refusals: dict[str, pd.DataFrame] = {}
    auxiliary_tables: dict[str, pd.DataFrame] = {}
    if args.smoke:
        frames = synthetic_frames(parameters)
        source_evidence = {domain: {"source": "generated diagnostic fixture"} for domain in frames}
    else:
        if not args.battery_package:
            raise ValueError("--battery-package is required for real-data processing")
        if not args.paderborn_processing or not args.milling_file:
            raise ValueError("--paderborn-processing and --milling-file are required for real-data processing")
        bearing, source_evidence["bearing"] = paderborn_features(Path(args.paderborn_processing).resolve())
        battery, battery_refused, source_evidence["battery"] = battery_features(
            Path(args.battery_package).resolve(), parameters=parameters
        )
        milling, source_evidence["milling"] = cnc14_features(Path(args.milling_file).resolve(), parameters)
        frames = {
            "bearing": add_measurement_quality(bearing),
            "battery": add_measurement_quality(battery),
            "milling": add_measurement_quality(milling),
        }
        refusals["battery"] = battery_refused
        hairlab_ood, source_evidence["hairlab_ood"] = hairlab_ood_audit(
            Path(args.battery_package).resolve(), parameters
        )
        refusals["hairlab_ood"] = hairlab_ood
        if args.nasa_mill:
            nasa, nasa_refused, source_evidence["milling_acoustic_vibration"] = nasa_mill_features(
                Path(args.nasa_mill).resolve(), parameters
            )
            frames["milling_acoustic_vibration"] = add_measurement_quality(nasa)
            refusals["milling_acoustic_vibration"] = nasa_refused
        if getattr(args, "xjtu_package", None):
            xjtu, source_evidence["bearing_xjtu_trajectory"] = xjtu_trajectory_features(
                Path(args.xjtu_package).resolve(), parameters
            )
            frames["bearing_xjtu_trajectory"] = add_measurement_quality(xjtu)
        if getattr(args, "phm2010_root", None):
            phm, source_evidence["milling_phm2010_trajectory"] = phm2010_trajectory_features(
                Path(args.phm2010_root).resolve(), parameters
            )
            auxiliary_tables["milling_phm2010_trajectory"] = add_measurement_quality(phm)

    domains: dict[str, dict] = {}
    for domain, frame in frames.items():
        frame = add_measurement_quality(frame)
        contract = validate_domain_frame(frame, domain)
        output_path = output_root / f"{domain}_features.csv"
        frame.to_csv(output_path, index=False)
        contract.update(source_evidence[domain])
        contract["output_sha256"] = sha256(output_path)
        domains[domain] = contract
    for domain, frame in refusals.items():
        frame.to_csv(output_root / f"{domain}_refusals.csv", index=False)
    for role, frame in auxiliary_tables.items():
        frame = add_measurement_quality(frame)
        output_path = output_root / f"{role}_features.csv"
        frame.to_csv(output_path, index=False)
        source_evidence[role]["output_sha256"] = sha256(output_path)

    manifest = {
        "processing_id": "FARC-R5-INTEGRATED-PROCESSING",
        "track": "EXPLORATORY" if not args.smoke else "DIAGNOSTIC_SMOKE",
        "processing_code_sha256": sha256(Path(__file__)),
        "parameter_registry_sha256": registry.digest,
        "resolved_parameters": parameters,
        "domains": domains,
        "executed_auxiliary_roles": {
            key: value for key, value in source_evidence.items() if key not in domains
        },
        "role_contract": "physical units are grouped; nested records never define independent sample size",
        "label_contract": "every outcome is a measured or published dataset variable; file termination is never a label",
        "mechanism_contract": "no statistical proxy is labeled as a physical wear mechanism measurement",
        "status": "VERIFIED_WITHIN_SCOPE",
    }
    (output_root / "PROCESSING_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--battery-package")
    parser.add_argument("--paderborn-processing")
    parser.add_argument("--milling-file")
    parser.add_argument("--nasa-mill")
    parser.add_argument("--xjtu-package")
    parser.add_argument("--phm2010-root")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--parameters", default=str(DEFAULT_PARAMETERS))
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    manifest = build(parse_args())
    print(json.dumps({"status": manifest["status"], "domains": sorted(manifest["domains"])}, sort_keys=True))


if __name__ == "__main__":
    main()
