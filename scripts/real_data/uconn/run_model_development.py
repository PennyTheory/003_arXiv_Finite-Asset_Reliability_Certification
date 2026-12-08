#!/usr/bin/env python3
"""Fit frozen battery ridge models without opening downstream outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_model(x: np.ndarray, y: np.ndarray) -> tuple[StandardScaler, Ridge]:
    scaler = StandardScaler().fit(x)
    model = Ridge(alpha=10.0, fit_intercept=True).fit(scaler.transform(x), y)
    return scaler, model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    processed = args.processed.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fit = pd.read_csv(processed / "fit.csv", dtype={"cell_id": str})
    development = pd.read_csv(processed / "development.csv", dtype={"cell_id": str})
    calibration = pd.read_csv(processed / "policy_calibration_inputs.csv", dtype={"cell_id": str})
    locked = pd.read_csv(processed / "locked_evaluation_inputs.csv", dtype={"cell_id": str})
    y_fit = fit["outcome_q_rpt10"].to_numpy(dtype=float)
    y_dev = development["outcome_q_rpt10"].to_numpy(dtype=float)
    feature_sets = {
        "anchor_capacity": [column for column in calibration if column.startswith("anchor_")],
        "enhanced_capacity_dcir": [column for column in calibration if column != "cell_id"],
    }
    if len(feature_sets["anchor_capacity"]) != 6 or len(feature_sets["enhanced_capacity_dcir"]) != 24:
        raise AssertionError("feature-set contract")
    predictions = {
        "policy_calibration": pd.DataFrame({"cell_id": calibration["cell_id"]}),
        "locked_evaluation": pd.DataFrame({"cell_id": locked["cell_id"]}),
    }
    models = {}
    diagnostics = {}
    for name, columns in feature_sets.items():
        scaler, model = fit_model(fit[columns].to_numpy(float), y_fit)
        dev_prediction = model.predict(scaler.transform(development[columns].to_numpy(float)))
        diagnostics[name] = {
            "development_mae_ah": float(mean_absolute_error(y_dev, dev_prediction)),
            "development_rmse_ah": float(root_mean_squared_error(y_dev, dev_prediction)),
            "development_failures_at_0_06_ah": int(np.sum(np.abs(dev_prediction - y_dev) > 0.06)),
            "diagnostic_only": True,
        }
        predictions["policy_calibration"][f"{name}__prediction_q_rpt10"] = model.predict(
            scaler.transform(calibration[columns].to_numpy(float))
        )
        predictions["locked_evaluation"][f"{name}__prediction_q_rpt10"] = model.predict(
            scaler.transform(locked[columns].to_numpy(float))
        )
        models[name] = {
            "features": columns,
            "ridge_alpha": 10.0,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "coefficient": model.coef_.tolist(),
            "intercept": float(model.intercept_),
        }
    output_hashes = {}
    for role, frame in predictions.items():
        path = output / f"{role}_predictions.csv"
        frame.to_csv(path, index=False)
        output_hashes[path.name] = sha256(path)
    model_path = output / "frozen_models.json"
    model_path.write_text(json.dumps(models, indent=2, sort_keys=True) + "\n")
    output_hashes[model_path.name] = sha256(model_path)
    summary = {
        "protocol_id": "FARC-R5-UCONN-MODEL-DEV-V1",
        "status": "VERIFIED_WITHIN_SCOPE",
        "fit_cells": len(fit),
        "development_cells": len(development),
        "policy_calibration_predictions": len(calibration),
        "locked_evaluation_predictions": len(locked),
        "development_diagnostics": diagnostics,
        "registered_policy": {
            "model": "enhanced_capacity_dcir",
            "retention": 1.0,
            "failure_tolerance_ah": 0.06,
            "target_risk": 0.20,
            "delta": 0.05,
        },
        "sealed_outcomes_opened": False,
        "input_hashes": {
            name: sha256(processed / name) for name in (
                "fit.csv", "development.csv", "policy_calibration_inputs.csv", "locked_evaluation_inputs.csv"
            )
        },
        "output_hashes": output_hashes,
    }
    (output / "model_development_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

