#!/usr/bin/env python3
"""Compact multi-seed evidence consolidation using temporary model outputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
EXTENSION_ROOT = repository_root() / "scripts" / "extension"
MODEL_CODE = EXTENSION_ROOT / "model" / "develop_models.py"
INDEPENDENT_CODE = EXTENSION_ROOT / "independent" / "recompute_results.py"
PARAMETER_CODE = EXTENSION_ROOT / "parameters" / "load_parameters.py"
NUMERICAL_TOLERANCE = 1e-12


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model():
    spec = importlib.util.spec_from_file_location("seed_sensitivity_model", MODEL_CODE)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError(f"cannot load {MODEL_CODE}")
    sys.modules["seed_sensitivity_model"] = module
    spec.loader.exec_module(module)
    return module


def load_parameters():
    spec = importlib.util.spec_from_file_location("integrated_parameter_registry_evidence", PARAMETER_CODE)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError(f"cannot load {PARAMETER_CODE}")
    sys.modules["integrated_parameter_registry_evidence"] = module
    spec.loader.exec_module(module)
    return module


def load_independent():
    spec = importlib.util.spec_from_file_location("seed_sensitivity_independent", INDEPENDENT_CODE)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError(f"cannot load {INDEPENDENT_CODE}")
    sys.modules["seed_sensitivity_independent"] = module
    spec.loader.exec_module(module)
    return module


def validate_seed_identity(
    report: dict,
    registered_seed: int,
    registry,
    model,
    input_root: Path,
) -> None:
    if report.get("status") != "VERIFIED_WITHIN_SCOPE":
        raise ValueError(f"seed {registered_seed}: model result is not verified within scope")
    if report.get("config", {}).get("seed") != registered_seed:
        raise ValueError(f"seed {registered_seed}: emitted seed identity disagrees")
    if report.get("parameter_registry_sha256") != registry.digest:
        raise ValueError(f"seed {registered_seed}: parameter-registry hash disagrees")
    if report.get("model_code_sha256") != model.sha256(MODEL_CODE):
        raise ValueError(f"seed {registered_seed}: model-code hash disagrees")
    input_hashes = report.get("input_hashes")
    if not input_hashes:
        raise ValueError(f"seed {registered_seed}: input hashes are missing")
    for name, expected in input_hashes.items():
        path = input_root / name
        if not path.is_file() or model.sha256(path) != expected:
            raise ValueError(f"seed {registered_seed}: current input differs: {name}")


def validate_actual_role_isolation(report: dict, registered_seed: int, core_domains: set[str]) -> int:
    traces = report.get("actual_role_trace")
    if not isinstance(traces, dict) or not traces:
        raise ValueError(f"seed {registered_seed}: actual role trace is missing")
    if not core_domains.issubset(traces):
        raise ValueError(f"seed {registered_seed}: core-domain role trace is incomplete")
    overlap_count = 0
    for domain, trace in traces.items():
        folds = trace.get("outer_folds")
        if domain not in core_domains and not folds:
            binary = trace.get("binary_protection", {})
            if binary.get("eligibility") != "INELIGIBLE_FOR_BINARY_PROTECTION":
                raise ValueError(
                    f"seed {registered_seed}: auxiliary {domain} lacks an explicit binary-protection exclusion"
                )
            if binary.get("core_gate_authority") is not False:
                raise ValueError(f"seed {registered_seed}: auxiliary {domain} has core-gate authority")
            continue
        if not isinstance(folds, list) or not folds:
            raise ValueError(f"seed {registered_seed}: {domain} has no actual outer-fold trace")
        for fold in folds:
            fit_units = set(fold.get("fit_units", []))
            development_units = set(fold.get("model_development_units", []))
            calibration_units = set(fold.get("protection_calibration_units", []))
            evaluation_units = set(fold.get("evaluation_units", []))
            computed_overlap = fit_units & evaluation_units
            declared_overlap = set(fold.get("overlap", []))
            if computed_overlap != declared_overlap:
                raise ValueError(
                    f"seed {registered_seed}: {domain} declared overlap disagrees with actual roles"
                )
            if development_units & calibration_units or development_units & evaluation_units or calibration_units & evaluation_units:
                raise ValueError(f"seed {registered_seed}: D/C/E physical-unit role overlap detected")
            if fold.get("candidate_count_at_protection") != 1:
                raise ValueError(f"seed {registered_seed}: protection did not compare exactly one candidate")
            overlap_count += len(computed_overlap)
    if overlap_count:
        raise ValueError(f"seed {registered_seed}: physical-unit overlap detected ({overlap_count})")
    return overlap_count


def validate_policy_rows(rows: pd.DataFrame, registered_seed: int, core_domains: set[str]) -> None:
    required = {
        "domain",
        "unit_id",
        "record_id",
        "outcome",
        "policy",
        "action",
        "realized_loss",
    }
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"seed {registered_seed}: policy rows lack {sorted(missing)}")
    if rows[list(required)].isna().any().any():
        raise ValueError(f"seed {registered_seed}: policy rows contain null contract fields")
    if not core_domains.issubset(set(rows["domain"])):
        raise ValueError(f"seed {registered_seed}: policy rows omit a core domain")
    expected_policies = {"anchor", "protected_enhanced", "enhancement_ablation"}
    if set(rows["policy"]) != expected_policies:
        raise ValueError(f"seed {registered_seed}: emitted policy set disagrees")
    key = ["domain", "unit_id", "record_id", "policy"]
    if "model" in rows.columns:
        key.append("model")
    if rows.duplicated(key).any():
        raise ValueError(f"seed {registered_seed}: duplicate policy-row key")
    record_key = ["domain", "unit_id", "record_id"]
    membership = rows.groupby(record_key, sort=False)["policy"].agg(set)
    if not membership.map(lambda value: value == expected_policies).all():
        raise ValueError(f"seed {registered_seed}: incomplete per-record policy membership")
    if not rows.groupby(record_key, sort=False)["outcome"].nunique().eq(1).all():
        raise ValueError(f"seed {registered_seed}: outcome differs across policies")
    loss = rows["realized_loss"].to_numpy(float)
    if not np.isfinite(loss).all() or np.any(loss < 0.0):
        raise ValueError(f"seed {registered_seed}: invalid realized loss")


def unit_effect_rows(rows: pd.DataFrame, seed: int) -> list[dict]:
    paired = (
        rows.loc[rows["policy"].isin(["anchor", "protected_enhanced"])]
        .groupby(["domain", "unit_id", "policy"], sort=True)["realized_loss"]
        .mean()
        .unstack("policy")
    )
    if set(paired.columns) != {"anchor", "protected_enhanced"} or paired.isna().any().any():
        raise ValueError(f"seed {seed}: complete paired physical-unit losses are required")
    difference = paired["protected_enhanced"] - paired["anchor"]
    return [
        {
            "seed": seed,
            "domain": domain,
            "unit_id": unit_id,
            "protected_enhanced_minus_anchor": float(value),
        }
        for (domain, unit_id), value in difference.items()
    ]


def independently_audit_seed(
    independent,
    source_root: Path,
    registry,
    production_effects: list[dict],
    registered_seed: int,
) -> dict:
    required_paths = {
        "draws": source_root / "posterior_draws.csv",
        "rows": source_root / "policy_rows.csv",
        "config": source_root / "FROZEN_MODEL_CONFIG.json",
    }
    missing = [name for name, path in required_paths.items() if not path.is_file()]
    if missing:
        raise ValueError(f"seed {registered_seed}: independent-audit inputs lack {missing}")
    frozen_config = json.loads(required_paths["config"].read_text(encoding="utf-8"))
    if frozen_config.get("seed") != registered_seed:
        raise ValueError(f"seed {registered_seed}: independent-audit config has a different seed")
    audited = independent.recompute(
        pd.read_csv(required_paths["draws"]),
        pd.read_csv(required_paths["rows"]),
        frozen_config,
        registry.path,
    )
    if audited["status"] != "VERIFIED_WITHIN_SCOPE":
        raise ValueError(f"seed {registered_seed}: independent row recomputation failed")
    observed = {row["domain"]: row for row in production_effects}
    recomputed = {row["domain"]: row for row in audited["paired_unit_bootstrap"]}
    if set(observed) != set(recomputed):
        raise ValueError(f"seed {registered_seed}: independent effect domains disagree")
    errors = [
        abs(
            observed[domain]["protected_enhanced_minus_anchor"]
            - recomputed[domain]["protected_enhanced_minus_anchor"]
        )
        for domain in observed
    ]
    point_error = max(errors, default=0.0)
    if point_error > NUMERICAL_TOLERANCE:
        raise ValueError(f"seed {registered_seed}: independent point effects disagree")
    return {
        "audit_program_sha256": sha256(INDEPENDENT_CODE),
        "row_keys_agree": audited["row_keys_agree"],
        "actions_and_retention_agree": audited["actions_and_retention_agree"],
        "maximum_numeric_error": audited["maximum_numeric_error"],
        "maximum_point_effect_error": point_error,
        "status": audited["status"],
    }


def paired_effects(
    rows: pd.DataFrame,
    seed: int,
    samples: int,
    core_domains: set[str],
    confidence_level: float,
) -> list[dict]:
    paired = (
        rows.loc[rows["policy"].isin(["anchor", "protected_enhanced"])]
        .groupby(["domain", "unit_id", "policy"], sort=True)["realized_loss"]
        .mean()
        .unstack("policy")
    )
    rng = np.random.default_rng(seed)
    tail = (1.0 - confidence_level) / 2.0
    results = []
    for domain, part in paired.groupby(level="domain", sort=True):
        difference = (part["protected_enhanced"] - part["anchor"]).to_numpy(float)
        means = np.empty(samples, dtype=float)
        offset = 0
        while offset < samples:
            count = min(2000, samples - offset)
            index = rng.integers(0, len(difference), size=(count, len(difference)))
            means[offset : offset + count] = difference[index].mean(axis=1)
            offset += count
        interval = np.quantile(means, [tail, 1.0 - tail])
        results.append(
            {
                "domain": domain,
                "core_domain": domain in core_domains,
                "physical_units": int(len(difference)),
                "protected_enhanced_minus_anchor": float(difference.mean()),
                "break_even_acquisition_cost": float(-difference.mean()),
                "bootstrap_interval": [float(interval[0]), float(interval[1])],
                "confidence_level": confidence_level,
                "probability_below_zero": float(np.mean(means < 0.0)),
            }
        )
    return results


def repeated_seed_effects(
    rows: pd.DataFrame,
    bootstrap_seed: int,
    samples: int,
    core_domains: set[str],
    confidence_level: float,
) -> list[dict]:
    paired = (
        rows.loc[rows["policy"].isin(["anchor", "protected_enhanced"])]
        .groupby(["seed", "domain", "unit_id", "policy"], sort=True)["realized_loss"]
        .mean()
        .unstack("policy")
    )
    if set(paired.columns) != {"anchor", "protected_enhanced"} or paired.isna().any().any():
        raise ValueError("repeated-seed analysis requires complete paired policy rows")
    paired["difference"] = paired["protected_enhanced"] - paired["anchor"]
    unit = paired["difference"].groupby(["domain", "unit_id"], sort=True).mean()
    rng = np.random.default_rng(bootstrap_seed)
    tail = (1.0 - confidence_level) / 2.0
    result = []
    for domain, part in unit.groupby(level="domain", sort=True):
        values = part.to_numpy(float)
        bootstrap = np.empty(samples, dtype=float)
        offset = 0
        while offset < samples:
            count = min(5000, samples - offset)
            index = rng.integers(0, len(values), size=(count, len(values)))
            bootstrap[offset : offset + count] = values[index].mean(axis=1)
            offset += count
        interval = np.quantile(bootstrap, [tail, 1.0 - tail])
        result.append(
            {
                "domain": domain,
                "core_domain": domain in core_domains,
                "physical_units": int(len(values)),
                "seed_count": int(paired.xs(domain, level="domain").index.get_level_values("seed").nunique()),
                "mean_protected_enhanced_minus_anchor": float(values.mean()),
                "break_even_acquisition_cost": float(-values.mean()),
                "unit_cluster_bootstrap_interval": [float(interval[0]), float(interval[1])],
                "confidence_level": confidence_level,
            }
        )
    return result


def reusable_seed_result(model, reuse_root: Path, input_root: Path, registry, seed: int):
    report_path = reuse_root / "DEVELOPMENT_REPORT.json"
    policy_path = reuse_root / "policy_rows.csv"
    config_path = reuse_root / "FROZEN_MODEL_CONFIG.json"
    if not all(path.is_file() for path in (report_path, policy_path, config_path)):
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("seed") != seed:
        return None
    if report.get("parameter_registry_sha256") != registry.digest:
        raise ValueError("reusable seed result has a different parameter registry")
    if report.get("model_code_sha256") != model.sha256(MODEL_CODE):
        raise ValueError("reusable seed result has a different model implementation")
    for name, expected in report.get("input_hashes", {}).items():
        path = input_root / name
        if not path.is_file() or model.sha256(path) != expected:
            raise ValueError(f"reusable seed input differs from the current manifest: {name}")
    return report, pd.read_csv(policy_path)


def run(args: argparse.Namespace) -> dict:
    model = load_model()
    independent = load_independent()
    parameter_module = load_parameters()
    registry = parameter_module.load_registry(args.parameters)
    parameters = registry.for_consumer("evidence_consolidation")
    core_domains = set(parameters["model.core_domains"])
    registered_seeds = parameters["evidence.seeds"]
    if not registered_seeds or len(registered_seeds) != len(set(registered_seeds)):
        raise ValueError("evidence.seeds must contain distinct registered seeds")
    seed_results = []
    repeated_rows = []
    input_root = Path(args.input_dir).resolve()
    reuse_root = Path(args.reuse_model_output).resolve() if args.reuse_model_output else None
    with tempfile.TemporaryDirectory(prefix="farc_seed_sensitivity_") as temporary:
        temporary_root = Path(temporary)
        for seed in registered_seeds:
            output = temporary_root / "model_output"
            reused = reusable_seed_result(model, reuse_root, input_root, registry, seed) if reuse_root else None
            if reused is None:
                model_args = argparse.Namespace(
                    input_dir=str(input_root),
                    output_dir=str(output),
                    parameters=str(registry.path),
                )
                report = model.run(model_args, registered_seed=seed)
                source_root = output
                policy_rows = pd.read_csv(output / "policy_rows.csv")
                provenance = "EXECUTED_FROM_CANONICAL_ENTRY"
            else:
                report, policy_rows = reused
                source_root = reuse_root
                provenance = "REUSED_HASH_IDENTICAL_ACTIVE_HIGH_BUDGET_RESULT"
            validate_seed_identity(report, seed, registry, model, input_root)
            overlap_count = validate_actual_role_isolation(report, seed, core_domains)
            validate_policy_rows(policy_rows, seed, core_domains)
            effects = paired_effects(
                policy_rows,
                seed,
                parameters["evidence.bootstrap_samples"],
                core_domains,
                parameters["evidence.confidence_level"],
            )
            independent_audit = independently_audit_seed(
                independent,
                source_root,
                registry,
                effects,
                seed,
            )
            seed_unit_effects = unit_effect_rows(policy_rows, seed)
            core = [row for row in effects if row["core_domain"]]
            seed_results.append(
                {
                    "seed": seed,
                    "provenance": provenance,
                    "effects": effects,
                    "core_directions_all_negative": len(core) == len(core_domains)
                    and all(row["protected_enhanced_minus_anchor"] < 0.0 for row in core),
                    "physical_unit_overlap_count": overlap_count,
                    "reachable_actions": report["config"]["reachable_actions_on_unit_probability_grid"],
                    "independent_row_audit": independent_audit,
                    "unit_effects": seed_unit_effects,
                }
            )
            admitted_rows = policy_rows.copy()
            admitted_rows["seed"] = seed
            repeated_rows.append(admitted_rows)
    admitted_seeds = [row["seed"] for row in seed_results]
    if admitted_seeds != registered_seeds:
        raise ValueError("admitted seed set does not exactly match the registered seed set")
    repeated = repeated_seed_effects(
        pd.concat(repeated_rows, ignore_index=True),
        registered_seeds[0],
        parameters["evidence.bootstrap_samples"],
        core_domains,
        parameters["evidence.confidence_level"],
    )
    core_repeated = {row["domain"]: row for row in repeated if row["core_domain"]}
    robustness = []
    for domain in sorted(core_domains):
        seed_deltas = [
            effect["protected_enhanced_minus_anchor"]
            for seed_result in seed_results
            for effect in seed_result["effects"]
            if effect["domain"] == domain
        ]
        repeated_row = core_repeated[domain]
        criteria = {
            "noninferiority_interval_upper_below_margin": repeated_row["unit_cluster_bootstrap_interval"][1]
            < parameters["evidence.maximum_seed_delta"],
            "noninferiority_seed_points_within_margin": max(seed_deltas)
            <= parameters["evidence.maximum_seed_delta"],
            "superiority_interval_upper_below_zero": repeated_row["unit_cluster_bootstrap_interval"][1]
            < parameters["evidence.interval_upper_limit"],
            "minimum_negative_seeds_met": sum(value < 0.0 for value in seed_deltas)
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
                "seed_point_estimates": seed_deltas,
                "criteria": criteria,
                "noninferiority_pass": criteria["noninferiority_pass"],
                "superiority_pass": criteria["superiority_pass"],
            }
        )
    result = {
        "analysis_id": "FARC-R5-MULTI-SEED-EVIDENCE-CONSOLIDATION",
        "track": "EVIDENCE_CONSOLIDATION",
        "budget_boundary": "canonical high-budget posterior configuration; exploratory evidence consolidation",
        "parameter_registry_sha256": registry.digest,
        "consolidation_program_sha256": sha256(Path(__file__).resolve()),
        "model_program_sha256": sha256(MODEL_CODE),
        "independent_row_audit_program_sha256": sha256(INDEPENDENT_CODE),
        "resolved_parameters": parameters,
        "seeds": seed_results,
        "repeated_seed_effects": repeated,
        "prospective_robustness": robustness,
        "all_core_domains_noninferior": all(row["noninferiority_pass"] for row in robustness),
        "at_least_one_core_domain_superior": any(row["superiority_pass"] for row in robustness),
        "composite_successor_positive": all(row["noninferiority_pass"] for row in robustness)
        and any(row["superiority_pass"] for row in robustness),
        "all_seed_core_directions_negative": all(row["core_directions_all_negative"] for row in seed_results),
        "all_role_splits_isolated": all(row["physical_unit_overlap_count"] == 0 for row in seed_results),
        "status": "VERIFIED_WITHIN_SCOPE",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--parameters", default=str(repository_root() / "configs" / "integrated_PARAMETERS.json"))
    parser.add_argument("--reuse-model-output")
    return parser.parse_args()


def main() -> None:
    result = run(parse_args())
    print(
        json.dumps(
            {
                "status": result["status"],
                "composite_successor_positive": result["composite_successor_positive"],
            }
        )
    )


if __name__ == "__main__":
    main()
