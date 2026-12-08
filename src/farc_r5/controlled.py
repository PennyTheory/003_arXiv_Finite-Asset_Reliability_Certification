"""Registered paired acquisition benchmark for FAR-C correctness tests."""
from __future__ import annotations

import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .certification import (
    activate_monotone_thresholds,
    audit_envelope_monotonicity,
    equal_simultaneous_delta,
    fixed_threshold_risk_frontier,
    greatest_executable_monotone_policy,
    minimum_zero_failure_units,
    monotone_quality_envelope,
)


QUALITY_LEVELS = {
    "horizon": (32, 128),
    "sampling_points": (16, 64),
    "noise_sd": (0.20, 0.05),
    "replications": (1, 4),
    "dropout": (0.50, 0.0),
    "shift": ("scale", "matched"),
}

# Frozen before the calibration seed is observed. The same numerical
# registry is deployable in every acquisition cell.
CONTROLLED_CONFIDENCE_THRESHOLDS = tuple(
    float(value) for value in np.round(np.linspace(0.0, 3.0, 61), 2)
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def simulate_factorial_assets(seed: int = 413013, unit_count: int = 256) -> pd.DataFrame:
    """Generate paired physical-unit outcomes under all registered conditions."""
    if unit_count < 2:
        raise ValueError("unit_count must be at least two")
    rng = np.random.default_rng(seed)
    labels = np.tile(np.array([-1, 1], dtype=np.int8), (unit_count + 1) // 2)[:unit_count]
    rng.shuffle(labels)
    random_effect = rng.normal(0.0, 0.34, size=(unit_count, 1, 1))
    innovations = rng.normal(size=(unit_count, 4, 128))
    dynamic = np.empty_like(innovations)
    dynamic[:, :, 0] = innovations[:, :, 0]
    for time_index in range(1, 128):
        dynamic[:, :, time_index] = (
            0.82 * dynamic[:, :, time_index - 1]
            + np.sqrt(1.0 - 0.82**2) * innovations[:, :, time_index]
        )
    time = np.arange(128, dtype=np.float64)
    mechanism = 0.12 + 0.78 * (1.0 - np.exp(-time / 34.0))
    latent = (
        labels[:, None, None] * mechanism[None, None, :]
        + random_effect
        + 0.52 * dynamic
    )
    measurement_noise = rng.normal(size=latent.shape)
    visibility_uniform = rng.uniform(size=latent.shape)

    rows = []
    cell_id = 0
    factors = list(QUALITY_LEVELS)
    for levels in product(*(QUALITY_LEVELS[factor] for factor in factors)):
        condition = dict(zip(factors, levels))
        horizon = int(condition["horizon"])
        sampling = min(int(condition["sampling_points"]), horizon)
        sample_indices = np.unique(
            np.linspace(0, horizon - 1, sampling, dtype=np.int64)
        )
        replication_indices = np.arange(int(condition["replications"]))
        selected_latent = latent[:, replication_indices][:, :, sample_indices]
        selected_noise = measurement_noise[:, replication_indices][:, :, sample_indices]
        selected_visibility = visibility_uniform[:, replication_indices][:, :, sample_indices]
        visible = selected_visibility >= float(condition["dropout"])
        gain = 0.72 if condition["shift"] == "scale" else 1.0
        bias = 0.16 if condition["shift"] == "scale" else 0.0
        observed = gain * selected_latent + bias + float(condition["noise_sd"]) * selected_noise
        visible_count = visible.sum(axis=(1, 2))
        if np.any(visible_count == 0):
            raise RuntimeError("registered dropout produced an empty unit")
        score = (observed * visible).sum(axis=(1, 2)) / visible_count
        prediction = np.where(score >= 0.0, 1, -1)
        failure = prediction != labels
        confidence = np.abs(score)
        for unit_index in range(unit_count):
            rows.append(
                {
                    "cell_id": cell_id,
                    **condition,
                    "unit_id": f"controlled_unit_{unit_index:04d}",
                    "label": int(labels[unit_index]),
                    "score": float(score[unit_index]),
                    "confidence": float(confidence[unit_index]),
                    "failure": int(failure[unit_index]),
                    "visible_samples": int(visible_count[unit_index]),
                }
            )
        cell_id += 1
    return pd.DataFrame(rows)


def certify_factorial_fixed_registry(
    assets: pd.DataFrame,
    *,
    target_risk: float = 0.10,
    family_delta: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Certify all cells using the precalibration threshold registry."""
    factors = list(QUALITY_LEVELS)
    cell_count = int(assets["cell_id"].nunique())
    expected_cells = int(np.prod([len(levels) for levels in QUALITY_LEVELS.values()]))
    if cell_count != expected_cells:
        raise ValueError("controlled factorial does not contain all registered cells")
    delta_cell = equal_simultaneous_delta(family_delta, cell_count)
    cell_rows = []
    candidate_rows = []
    for cell_id, group in assets.groupby("cell_id", sort=True):
        frontier = fixed_threshold_risk_frontier(
            group["failure"].to_numpy(),
            group["confidence"].to_numpy(),
            CONTROLLED_CONFIDENCE_THRESHOLDS,
            target_risk=target_risk,
            delta=delta_cell,
        )
        passing = frontier.loc[frontier.certified].sort_values(
            ["accepted_units", "confidence_threshold"], ascending=[False, True]
        )
        selected = passing.iloc[0] if len(passing) else None
        candidate_rows.append(
            {
                "cell_id": int(cell_id),
                "retention": 0.0,
                "confidence_threshold": np.nan,
                "accepted_units": 0,
                "failures": 0,
                "risk_upper": np.nan,
            }
        )
        for candidate in passing.itertuples(index=False):
            candidate_rows.append(
                {
                    "cell_id": int(cell_id),
                    "retention": float(candidate.retention),
                    "confidence_threshold": float(candidate.confidence_threshold),
                    "accepted_units": int(candidate.accepted_units),
                    "failures": int(candidate.failures),
                    "risk_upper": float(candidate.risk_upper),
                }
            )
        cell_rows.append(
            {
                "cell_id": int(cell_id),
                **{factor: group[factor].iloc[0] for factor in factors},
                "unit_count": len(group),
                "full_failures": int(group["failure"].sum()),
                "full_empirical_risk": float(group["failure"].mean()),
                "raw_safe_retention": float(selected.retention) if selected is not None else 0.0,
                "raw_accepted_units": int(selected.accepted_units) if selected is not None else 0,
                "raw_accepted_failures": int(selected.failures) if selected is not None else 0,
                "raw_risk_upper": float(selected.risk_upper) if selected is not None else None,
                "raw_confidence_threshold": float(selected.confidence_threshold) if selected is not None else None,
                "threshold_count": len(CONTROLLED_CONFIDENCE_THRESHOLDS),
                "threshold_delta_bonferroni": delta_cell / len(CONTROLLED_CONFIDENCE_THRESHOLDS),
                "threshold_source": "precalibration_fixed_registry",
                "target_risk": target_risk,
                "cell_delta": delta_cell,
            }
        )
    cells = monotone_quality_envelope(pd.DataFrame(cell_rows), QUALITY_LEVELS)
    cells = greatest_executable_monotone_policy(
        cells, pd.DataFrame(candidate_rows), QUALITY_LEVELS
    )
    audit = audit_envelope_monotonicity(
        cells, QUALITY_LEVELS, response="operational_safe_retention"
    )
    return cells, audit


def write_factorial_result(
    output: Path,
    *,
    seed: int = 523013,
    unit_count: int = 256,
    target_risk: float = 0.10,
    family_delta: float = 0.05,
) -> dict[str, object]:
    """Write the isolated fixed-threshold controlled result."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"immutable result already exists: {output}")
    output.mkdir(parents=True)
    assets = simulate_factorial_assets(seed=seed, unit_count=unit_count)
    cells, audit = certify_factorial_fixed_registry(
        assets, target_risk=target_risk, family_delta=family_delta
    )
    raw_audit = audit_envelope_monotonicity(
        cells, QUALITY_LEVELS, response="raw_safe_retention"
    )
    registry = pd.DataFrame(
        {"confidence_threshold": CONTROLLED_CONFIDENCE_THRESHOLDS}
    )
    assets_path = output / "paired_assets.csv"
    cells_path = output / "cell_certificates.csv"
    audit_path = output / "monotonicity_audit.csv"
    raw_audit_path = output / "raw_monotonicity_audit.csv"
    registry_path = output / "fixed_threshold_registry.csv"
    assets.to_csv(assets_path, index=False)
    cells.to_csv(cells_path, index=False)
    audit.to_csv(audit_path, index=False)
    raw_audit.to_csv(raw_audit_path, index=False)
    registry.to_csv(registry_path, index=False)
    cell_count = int(cells.shape[0])
    threshold_count = len(CONTROLLED_CONFIDENCE_THRESHOLDS)
    manifest = {
        "protocol_id": "FARC-R5-CONTROLLED-FACTORIAL-V2",
        "seed": seed,
        "unit_count": unit_count,
        "cell_count": cell_count,
        "threshold_source": "precalibration_fixed_registry",
        "threshold_count_per_cell": threshold_count,
        "paired_adjacent_comparisons": int(len(audit)),
        "monotonicity_violations": int(audit["violation"].sum()),
        "raw_monotonicity_violations": int(raw_audit["violation"].sum()),
        "target_risk": target_risk,
        "family_delta": family_delta,
        "cell_delta_bonferroni": family_delta / cell_count,
        "threshold_delta_bonferroni": family_delta / cell_count / threshold_count,
        "minimum_zero_failure_units_worst_case_threshold": minimum_zero_failure_units(
            target_risk, family_delta, cell_count * threshold_count
        ),
        "positive_raw_retention_cells": int((cells["raw_safe_retention"] > 0).sum()),
        "positive_certified_retention_cells": int(
            (cells["certified_safe_retention"] > 0).sum()
        ),
        "active_executable_policy_cells": int(cells["policy_active"].sum()),
        "files": {
            path.name: _sha256(path)
            for path in (
                assets_path,
                cells_path,
                audit_path,
                raw_audit_path,
                registry_path,
            )
        },
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest
