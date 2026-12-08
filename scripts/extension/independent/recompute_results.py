#!/usr/bin/env python3
"""Independent result recomputation; intentionally imports no production module."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
EXTENSION_ROOT = repository_root() / "scripts" / "extension"
PARAMETER_CODE = EXTENSION_ROOT / "parameters" / "load_parameters.py"


def load_parameter_module():
    spec = importlib.util.spec_from_file_location("integrated_parameter_registry_independent", PARAMETER_CODE)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError(f"cannot load {PARAMETER_CODE}")
    sys.modules["integrated_parameter_registry_independent"] = module
    spec.loader.exec_module(module)
    return module


PARAMETERS = load_parameter_module()
DEFAULT_PARAMETERS = PARAMETERS.DEFAULT_REGISTRY
DEFAULT_INDEPENDENT_PARAMETERS = PARAMETERS.load_registry().for_consumer("independent")
CORE_DOMAINS = set(DEFAULT_INDEPENDENT_PARAMETERS["model.core_domains"])
NUMERICAL_TOLERANCE = 1e-12


def choose_action(part: pd.DataFrame, config: dict) -> dict:
    probability = part["pmf_event"].to_numpy(float)
    weight = part["draw_weight"].to_numpy(float)
    if (
        len(probability) == 0
        or not np.isfinite(probability).all()
        or np.any(probability < 0.0)
        or np.any(probability > 1.0)
    ):
        raise ValueError("independent recomputation found an invalid PMF draw")
    if not np.isfinite(weight).all() or np.any(weight < 0.0) or weight.sum() <= 0.0:
        raise ValueError("independent recomputation found invalid posterior weights")
    weight = weight / weight.sum()
    loss = config["loss"]
    values = {
        "CONTINUE": probability * loss["unsafe_continue"],
        "INTERVENE": (1.0 - probability) * loss["unnecessary_intervention"],
        "REFUSE": np.full(len(part), loss["refusal"]),
    }
    expected = {name: float(np.dot(weight, vector)) for name, vector in values.items()}
    damage = {
        name: float(np.dot(weight, (vector > config["risk_budget"]).astype(float)))
        for name, vector in values.items()
    }
    action_order = ("CONTINUE", "INTERVENE", "REFUSE")
    safe = [
        name for name in action_order
        if damage[name] <= config["damage_alpha"] + NUMERICAL_TOLERANCE
    ]
    if "REFUSE" not in safe:
        raise ValueError("independent recomputation found unsafe refusal")
    minimum_expected = min(expected[name] for name in safe)
    tied = [
        name for name in safe
        if expected[name] <= minimum_expected + NUMERICAL_TOLERANCE
    ]
    action = min(tied, key=action_order.index)
    return {"action": action, "expected": expected, "damage": damage}


def paired_unit_bootstrap(
    rows: pd.DataFrame,
    seed: int,
    samples: int,
    core_domains: set[str] | None = None,
) -> list[dict]:
    if core_domains is None:
        core_domains = CORE_DOMAINS
    paired = (
        rows.loc[rows["policy"].isin(["anchor", "protected_enhanced"])]
        .groupby(["domain", "unit_id", "policy"], sort=True)["realized_loss"]
        .mean()
        .unstack("policy")
    )
    if set(paired.columns) != {"anchor", "protected_enhanced"}:
        raise ValueError("independent paired bootstrap requires anchor and protected unit losses")
    rng = np.random.default_rng(seed)
    results = []
    for domain, part in paired.groupby(level="domain", sort=True):
        differences = (part["protected_enhanced"] - part["anchor"]).to_numpy(float)
        if len(differences) < 3:
            raise ValueError(f"{domain}: fewer than three physical units")
        bootstrap_means = np.empty(samples, dtype=float)
        offset = 0
        while offset < samples:
            count = min(5000, samples - offset)
            indices = rng.integers(0, len(differences), size=(count, len(differences)))
            bootstrap_means[offset : offset + count] = differences[indices].mean(axis=1)
            offset += count
        interval = np.quantile(bootstrap_means, [0.025, 0.975])
        results.append(
            {
                "domain": domain,
                "core_domain": domain in core_domains,
                "physical_units": int(len(differences)),
                "protected_enhanced_minus_anchor": float(differences.mean()),
                "break_even_acquisition_cost": float(-differences.mean()),
                "bootstrap_interval_95": [float(interval[0]), float(interval[1])],
                "bootstrap_probability_below_zero": float(np.mean(bootstrap_means < 0.0)),
                "positive_loss_reduction": bool(interval[1] < 0.0),
            }
        )
    return results


def recompute(
    draws: pd.DataFrame,
    production: pd.DataFrame,
    config: dict,
    parameter_path: str | Path = DEFAULT_PARAMETERS,
) -> dict:
    registry = PARAMETERS.load_registry(parameter_path)
    parameters = registry.for_consumer("independent")
    if config.get("parameter_registry_sha256") != registry.digest:
        raise ValueError("model config and independent parameter-registry hashes disagree")
    key = ["domain", "unit_id", "record_id", "outcome", "policy"]
    if "model" in draws.columns:
        key.append("model")
    rows = []
    for values, part in draws.groupby(key, sort=False):
        if not np.isclose(part["draw_weight"].sum(), 1.0, atol=1e-10):
            raise ValueError(f"posterior weight contract failed: {values}")
        decision = choose_action(part, config)
        fields = dict(zip(key, values if isinstance(values, tuple) else (values,)))
        domain = fields["domain"]
        unit_id = fields["unit_id"]
        record_id = fields["record_id"]
        outcome = fields["outcome"]
        policy = fields["policy"]
        action = decision["action"]
        realized = {
            "CONTINUE": outcome * config["loss"]["unsafe_continue"],
            "INTERVENE": (1 - outcome) * config["loss"]["unnecessary_intervention"],
            "REFUSE": config["loss"]["refusal"],
        }[action]
        row = {
                "domain": domain,
                "unit_id": unit_id,
                "record_id": record_id,
                "outcome": int(outcome),
                "policy": policy,
                "action": action,
                "realized_loss": float(realized),
                "retained": int(action != "REFUSE"),
                "expected_loss_continue": decision["expected"]["CONTINUE"],
                "expected_loss_intervene": decision["expected"]["INTERVENE"],
                "expected_loss_refuse": decision["expected"]["REFUSE"],
                "damage_probability_continue": decision["damage"]["CONTINUE"],
                "damage_probability_intervene": decision["damage"]["INTERVENE"],
                "damage_probability_refuse": decision["damage"]["REFUSE"],
            }
        if "model" in key:
            row["model"] = fields["model"]
        rows.append(row)
    independent = pd.DataFrame(rows).sort_values(key).reset_index(drop=True)
    observed = production.sort_values(key).reset_index(drop=True)
    if independent[key].to_dict(orient="records") != observed[key].to_dict(orient="records"):
        raise ValueError("production and independent row keys disagree")
    exact_columns = ["action", "retained"]
    numeric_columns = [name for name in independent if name not in key + exact_columns]
    exact = all(np.array_equal(independent[name], observed[name]) for name in exact_columns)
    maximum_error = max(
        float(np.max(np.abs(independent[name].to_numpy(float) - observed[name].to_numpy(float))))
        for name in numeric_columns
    )
    unit = (
        independent.groupby(["domain", "unit_id", "policy"], sort=True)
        .agg(mean_loss=("realized_loss", "mean"), retention=("retained", "mean"))
        .reset_index()
    )
    summary = (
        unit.groupby(["domain", "policy"], sort=True)
        .agg(physical_units=("unit_id", "size"), mean_unit_loss=("mean_loss", "mean"), mean_unit_retention=("retention", "mean"))
        .reset_index()
    )
    paired_effects = paired_unit_bootstrap(
        independent,
        parameters["independent.seed"],
        parameters["independent.bootstrap_samples"],
        set(parameters["model.core_domains"]),
    )
    core_effects = [row for row in paired_effects if row["core_domain"]]
    return {
        "audit_id": "FARC-R5-INDEPENDENT-ROW-RECOMPUTE",
        "method": "raw posterior-draw recomputation without importing production aggregation",
        "parameter_registry_sha256": registry.digest,
        "resolved_parameters": parameters,
        "row_keys_agree": True,
        "actions_and_retention_agree": exact,
        "maximum_numeric_error": maximum_error,
        "summary": summary.to_dict(orient="records"),
        "paired_unit_bootstrap": paired_effects,
        "core_domains_separately_positive": bool(
            len(core_effects) == len(parameters["model.core_domains"])
            and all(row["positive_loss_reduction"] for row in core_effects)
        ),
        "bootstrap_samples": parameters["independent.bootstrap_samples"],
        "bootstrap_seed": parameters["independent.seed"],
        "status": "VERIFIED_WITHIN_SCOPE" if exact and maximum_error <= 1e-12 else "REFUTED",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", required=True)
    parser.add_argument("--policy-rows", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--parameters", default=str(DEFAULT_PARAMETERS))
    args = parser.parse_args()
    result = recompute(
        pd.read_csv(args.draws),
        pd.read_csv(args.policy_rows),
        json.loads(Path(args.config).read_text()),
        args.parameters,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "maximum_numeric_error": result["maximum_numeric_error"]}, sort_keys=True))


if __name__ == "__main__":
    main()
