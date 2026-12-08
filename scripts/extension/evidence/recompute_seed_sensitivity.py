#!/usr/bin/env python3
"""Independent four-seed recomputation without importing production consolidation."""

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


HERE = Path(__file__).resolve().parent
EXTENSION_ROOT = repository_root() / "scripts" / "extension"
PARAMETER_CODE = EXTENSION_ROOT / "parameters" / "load_parameters.py"
NUMERICAL_TOLERANCE = 1e-12


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_parameter_module():
    spec = importlib.util.spec_from_file_location("independent_seed_registry", PARAMETER_CODE)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError(f"cannot load {PARAMETER_CODE}")
    sys.modules["independent_seed_registry"] = module
    spec.loader.exec_module(module)
    return module


def independent_repeated_effects(
    unit_effects: pd.DataFrame,
    seed: int,
    samples: int,
    confidence_level: float,
) -> list[dict]:
    unit = unit_effects.groupby(["domain", "unit_id"], sort=True)["difference"].mean()
    tail = (1.0 - confidence_level) / 2.0
    rng = np.random.default_rng(seed)
    output = []
    for domain, part in unit.groupby(level="domain", sort=True):
        values = part.to_numpy(float)
        means = np.empty(samples, dtype=float)
        offset = 0
        while offset < samples:
            count = min(1379, samples - offset)
            indices = rng.integers(0, len(values), size=(count, len(values)))
            means[offset : offset + count] = values[indices].mean(axis=1)
            offset += count
        interval = np.quantile(means, [tail, 1.0 - tail])
        output.append(
            {
                "domain": domain,
                "physical_units": int(len(values)),
                "mean": float(values.mean()),
                "interval": [float(interval[0]), float(interval[1])],
            }
        )
    return output


def recompute(production: dict, production_program: Path, registry_path: Path) -> dict:
    parameters_module = load_parameter_module()
    registry = parameters_module.load_registry(registry_path)
    parameters = registry.for_consumer("evidence_consolidation")
    if production.get("parameter_registry_sha256") != registry.digest:
        raise ValueError("production and independent parameter-registry hashes disagree")
    production_hash = sha256(production_program)
    if production.get("consolidation_program_sha256") != production_hash:
        raise ValueError("production consolidation-program hash disagrees")

    registered_seeds = parameters["evidence.seeds"]
    seed_records = production.get("seeds", [])
    observed_seeds = [row.get("seed") for row in seed_records]
    if observed_seeds != registered_seeds or len(observed_seeds) != len(set(observed_seeds)):
        raise ValueError("production does not contain the exact registered seed sequence")
    if not all(row.get("physical_unit_overlap_count") == 0 for row in seed_records):
        raise ValueError("production admitted a role-overlapping seed")
    if not all(row.get("independent_row_audit", {}).get("status") == "VERIFIED_WITHIN_SCOPE" for row in seed_records):
        raise ValueError("production admitted a seed without independent row closure")

    unit_rows = []
    for seed_record in seed_records:
        for row in seed_record.get("unit_effects", []):
            unit_rows.append(
                {
                    "seed": row["seed"],
                    "domain": row["domain"],
                    "unit_id": row["unit_id"],
                    "difference": row["protected_enhanced_minus_anchor"],
                }
            )
    unit_effects = pd.DataFrame(unit_rows)
    required = {"seed", "domain", "unit_id", "difference"}
    if unit_effects.empty or set(unit_effects.columns) != required:
        raise ValueError("production lacks the independent unit-effect contract")
    if unit_effects.duplicated(["seed", "domain", "unit_id"]).any():
        raise ValueError("duplicate seed/domain/physical-unit effect")
    counts = unit_effects.groupby(["domain", "unit_id"])["seed"].nunique()
    if not counts.eq(len(registered_seeds)).all():
        raise ValueError("physical-unit seed coverage is incomplete")

    production_seed_effect = {
        (seed_record["seed"], effect["domain"]): effect["protected_enhanced_minus_anchor"]
        for seed_record in seed_records
        for effect in seed_record["effects"]
    }
    independent_seed_effect = unit_effects.groupby(["seed", "domain"])["difference"].mean()
    seed_errors = [
        abs(value - production_seed_effect[key])
        for key, value in independent_seed_effect.items()
    ]
    maximum_seed_error = max(seed_errors, default=0.0)
    if maximum_seed_error > NUMERICAL_TOLERANCE:
        raise ValueError("independent seed point estimates disagree")

    repeated = independent_repeated_effects(
        unit_effects,
        registered_seeds[0],
        parameters["evidence.bootstrap_samples"],
        parameters["evidence.confidence_level"],
    )
    production_repeated = {row["domain"]: row for row in production["repeated_seed_effects"]}
    repeated_errors = []
    for row in repeated:
        expected = production_repeated[row["domain"]]
        repeated_errors.extend(
            [
                abs(row["mean"] - expected["mean_protected_enhanced_minus_anchor"]),
                abs(row["interval"][0] - expected["unit_cluster_bootstrap_interval"][0]),
                abs(row["interval"][1] - expected["unit_cluster_bootstrap_interval"][1]),
            ]
        )
    maximum_repeated_error = max(repeated_errors, default=0.0)
    if maximum_repeated_error > NUMERICAL_TOLERANCE:
        raise ValueError("independent repeated-seed estimates disagree")

    independent_repeated = {row["domain"]: row for row in repeated}
    core_domains = set(parameters["model.core_domains"])
    robustness = []
    for domain in sorted(core_domains):
        point = independent_seed_effect.xs(domain, level="domain").reindex(registered_seeds)
        if point.isna().any():
            raise ValueError(f"{domain}: missing registered seed point estimate")
        criteria = {
            "noninferiority_interval_upper_below_margin": independent_repeated[domain]["interval"][1]
            < parameters["evidence.maximum_seed_delta"],
            "noninferiority_seed_points_within_margin": float(point.max())
            <= parameters["evidence.maximum_seed_delta"],
            "superiority_interval_upper_below_zero": independent_repeated[domain]["interval"][1]
            < parameters["evidence.interval_upper_limit"],
            "minimum_negative_seeds_met": int((point < 0.0).sum())
            >= parameters["evidence.minimum_negative_seeds"],
        }
        criteria["noninferiority_pass"] = bool(
            criteria["noninferiority_interval_upper_below_margin"]
            and criteria["noninferiority_seed_points_within_margin"]
        )
        criteria["superiority_pass"] = bool(
            criteria["superiority_interval_upper_below_zero"]
            and criteria["minimum_negative_seeds_met"]
        )
        robustness.append(
            {
                "domain": domain,
                "criteria": criteria,
                "noninferiority_pass": criteria["noninferiority_pass"],
                "superiority_pass": criteria["superiority_pass"],
            }
        )
    production_robustness = {row["domain"]: row for row in production["prospective_robustness"]}
    for row in robustness:
        expected = production_robustness.get(row["domain"])
        if expected is None or row["criteria"] != expected["criteria"]:
            raise ValueError(f"{row['domain']}: independent robustness criteria disagree")
        if row["noninferiority_pass"] != expected["noninferiority_pass"] or row["superiority_pass"] != expected["superiority_pass"]:
            raise ValueError(f"{row['domain']}: independent robustness decision disagrees")

    all_noninferior = all(row["noninferiority_pass"] for row in robustness)
    any_superior = any(row["superiority_pass"] for row in robustness)
    composite_positive = all_noninferior and any_superior
    if production.get("all_core_domains_noninferior") != all_noninferior:
        raise ValueError("independent all-domain noninferiority decision disagrees")
    if production.get("at_least_one_core_domain_superior") != any_superior:
        raise ValueError("independent at-least-one-domain superiority decision disagrees")
    if production.get("composite_successor_positive") != composite_positive:
        raise ValueError("independent composite successor decision disagrees")
    all_seed_directions_negative = all(
        bool((independent_seed_effect.xs(seed, level="seed").reindex(sorted(core_domains)) < 0.0).all())
        for seed in registered_seeds
    )
    if production.get("all_seed_core_directions_negative") != all_seed_directions_negative:
        raise ValueError("independent all-seed direction flag disagrees")
    if production.get("all_role_splits_isolated") is not True:
        raise ValueError("production top-level role-isolation flag disagrees")

    return {
        "audit_id": "FARC-R5-INDEPENDENT-MULTI-SEED-RECOMPUTE",
        "method": "independent unit-effect aggregation without production consolidation imports",
        "independent_program_sha256": sha256(Path(__file__).resolve()),
        "production_program_sha256": production_hash,
        "parameter_registry_sha256": registry.digest,
        "registered_seed_sequence_agrees": True,
        "all_seed_role_and_row_gates_closed": True,
        "maximum_seed_point_error": maximum_seed_error,
        "maximum_repeated_seed_error": maximum_repeated_error,
        "prospective_robustness": robustness,
        "all_core_domains_noninferior": all_noninferior,
        "at_least_one_core_domain_superior": any_superior,
        "composite_successor_positive": composite_positive,
        "all_seed_core_directions_negative": all_seed_directions_negative,
        "all_role_splits_isolated": True,
        "status": "VERIFIED_WITHIN_SCOPE",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--production-result", required=True)
    parser.add_argument("--production-program", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--parameters",
        default=str(repository_root() / "configs" / "integrated_PARAMETERS.json"),
    )
    args = parser.parse_args()
    result = recompute(
        json.loads(Path(args.production_result).read_text(encoding="utf-8")),
        Path(args.production_program),
        Path(args.parameters),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "composite_successor_positive": result["composite_successor_positive"]}, sort_keys=True))


if __name__ == "__main__":
    main()
