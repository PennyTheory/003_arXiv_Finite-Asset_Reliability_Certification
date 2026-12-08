"""Controlled comparisons centered on false authorization, not accuracy."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from .planning import clopper_pearson_upper


def _selected_retention(passing: np.ndarray, accepted: np.ndarray, total: int) -> float:
    if not passing.any():
        return 0.0
    return float(accepted[passing].max() / total)


def run_selection_comparison(
    *,
    repetitions: int = 4000,
    seed: int = 913013,
    calibration_units: int = 80,
    true_risk: float = 0.22,
    target_risk: float = 0.20,
    delta: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare familywise authorization when every candidate policy is unsafe."""
    if true_risk <= target_risk:
        raise ValueError("comparison requires an unsafe true risk")
    rng = np.random.default_rng(seed)
    scores = np.linspace(0.0, 1.0, calibration_units, endpoint=False) + 0.5 / calibration_units
    thresholds = np.linspace(0.0, 0.9, 10)
    accepted = np.array([(scores >= threshold).sum() for threshold in thresholds])
    minimum_retained = 20
    records: list[dict[str, object]] = []
    for repetition in range(repetitions):
        errors = rng.binomial(1, true_risk, calibration_units)
        failures = np.array([errors[scores >= threshold].sum() for threshold in thresholds])
        corrected_upper = np.array(
            [clopper_pearson_upper(int(k), int(n), delta / len(thresholds)) for k, n in zip(failures, accepted)]
        )
        uncorrected_upper = np.array(
            [clopper_pearson_upper(int(k), int(n), delta) for k, n in zip(failures, accepted)]
        )
        corrected = corrected_upper <= target_risk
        uncorrected = uncorrected_upper <= target_risk
        empirical = (accepted >= minimum_retained) & (failures / accepted <= target_risk)
        methods = {
            "FAR-C simultaneous fixed registry": corrected,
            "uncorrected threshold selection": uncorrected,
            "empirical abstention without risk bound": empirical,
        }
        for method, passing in methods.items():
            authorized = bool(passing.any())
            records.append(
                {
                    "repetition": repetition,
                    "method": method,
                    "authorized": authorized,
                    "false_authorization": authorized,
                    "selected_retention": _selected_retention(passing, accepted, calibration_units),
                }
            )
        accuracy_authorized = errors.mean() <= target_risk
        records.append(
            {
                "repetition": repetition,
                "method": "overall accuracy gate",
                "authorized": bool(accuracy_authorized),
                "false_authorization": bool(accuracy_authorized),
                "selected_retention": 1.0 if accuracy_authorized else 0.0,
            }
        )
    raw = pd.DataFrame(records)
    summary = (
        raw.groupby("method", sort=True)
        .agg(
            repetitions=("repetition", "nunique"),
            false_authorization_rate=("false_authorization", "mean"),
            mean_reported_retention=("selected_retention", "mean"),
            authorization_rate=("authorized", "mean"),
        )
        .reset_index()
    )
    summary["true_risk"] = true_risk
    summary["target_risk"] = target_risk
    return summary, raw


def run_shift_comparison(
    *,
    repetitions: int = 4000,
    seed: int = 923013,
    calibration_units: int = 40,
    development_risk: float = 0.05,
    deployment_risk: float = 0.25,
    target_risk: float = 0.10,
    delta: float = 0.05,
) -> pd.DataFrame:
    """Separate model-conditional/marginal evidence from deployment calibration."""
    rng = np.random.default_rng(seed)
    counts = {
        "model-conditional posterior only": 0,
        "split-conformal marginal coverage only": 0,
        "FAR-C independent deployment calibration": 0,
    }
    for _ in range(repetitions):
        development_errors = rng.binomial(1, development_risk, calibration_units)
        deployment_errors = rng.binomial(1, deployment_risk, calibration_units)
        development_failures = int(development_errors.sum())
        # Beta(1,1) prior and the registered homogeneous Bernoulli development
        # model. This is a real posterior calculation, not a proxy for one.
        posterior_safe_probability = float(
            beta.cdf(
                target_risk,
                development_failures + 1,
                calibration_units - development_failures + 1,
            )
        )
        counts["model-conditional posterior only"] += int(
            posterior_safe_probability >= 0.95
        )
        # With n=40 and nominal 90% split-conformal coverage, the higher rank is
        # ceil((n+1)*0.9)=37. A two-level residual score has q <= the action
        # tolerance exactly when no more than three development residuals exceed
        # that tolerance. It remains a marginal development guarantee.
        counts["split-conformal marginal coverage only"] += int(
            development_failures <= 3
        )
        counts["FAR-C independent deployment calibration"] += int(
            clopper_pearson_upper(
                int(deployment_errors.sum()), calibration_units, delta
            )
            <= target_risk
        )
    rows = []
    for method, authorizations in counts.items():
        rows.append(
            {
                "method": method,
                "repetitions": repetitions,
                "authorization_rate": authorizations / repetitions,
                "false_authorization_rate": authorizations / repetitions,
                "development_risk": development_risk,
                "deployment_risk": deployment_risk,
                "target_risk": target_risk,
            }
        )
    return pd.DataFrame(rows)


def write_method_comparison(output: Path) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=False)
    selection, raw = run_selection_comparison()
    shift = run_shift_comparison()
    selection.to_csv(output / "selection_comparison.csv", index=False)
    raw.to_csv(output / "selection_repetitions.csv", index=False)
    shift.to_csv(output / "shift_comparison.csv", index=False)
    manifest = {
        "protocol_id": "FARC-R5-METHOD-COMPARISON-V2",
        "selection_seed": 913013,
        "shift_seed": 923013,
        "repetitions_per_panel": 4000,
        "primary_endpoint": "false_authorization_rate",
        "selection_methods": selection.method.tolist(),
        "shift_methods": shift.method.tolist(),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest
