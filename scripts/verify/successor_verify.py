from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def close(actual: float, expected: float, tolerance: float) -> None:
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError(f"expected {expected!r}, observed {actual!r}")


def load_unit_effects(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"seed", "domain", "unit_id", "protected_minus_anchor"}
    if not rows or set(rows[0]) != required:
        raise AssertionError("unit-effect contract is missing or malformed")
    parsed = [
        {
            "seed": int(row["seed"]),
            "domain": row["domain"],
            "unit_id": row["unit_id"],
            "difference": float(row["protected_minus_anchor"]),
        }
        for row in rows
    ]
    keys = [(row["seed"], row["domain"], row["unit_id"]) for row in parsed]
    if len(keys) != len(set(keys)):
        raise AssertionError("duplicate unit-effect key")
    if not all(math.isfinite(float(row["difference"])) for row in parsed):
        raise AssertionError("non-finite unit effect")
    return parsed


def verify_successor(root: Path, expected: dict) -> dict[str, object]:
    manifest = load_json(root / "manifest.json")
    records_path = root / "unit_effects.csv"
    if manifest.get("synthetic_program_verification_only") is not True:
        raise AssertionError("synthetic verification scope is not explicit")
    if manifest.get("not_real_data_regeneration") is not True:
        raise AssertionError("real-data non-regeneration boundary is missing")
    if hashlib.sha256(records_path.read_bytes()).hexdigest() != manifest.get("unit_effects_sha256"):
        raise AssertionError("unit-effect file hash disagrees with its manifest")

    rows = load_unit_effects(records_path)
    registered_seeds = [int(seed) for seed in expected["registered_seeds"]]
    domain_expected = expected["domains"]
    observed_domains = sorted({str(row["domain"]) for row in rows})
    if observed_domains != sorted(domain_expected):
        raise AssertionError("domain set differs from the frozen assertion set")

    by_seed_domain: dict[tuple[int, str], list[float]] = defaultdict(list)
    by_domain_unit: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        seed = int(row["seed"])
        domain = str(row["domain"])
        if seed not in registered_seeds:
            raise AssertionError("unregistered seed in unit effects")
        by_seed_domain[(seed, domain)].append(float(row["difference"]))
        by_domain_unit[(domain, str(row["unit_id"]))].append(float(row["difference"]))

    point_estimates: dict[str, list[float]] = {}
    for domain in observed_domains:
        unit_ids = sorted(unit for observed_domain, unit in by_domain_unit if observed_domain == domain)
        if len(unit_ids) != int(domain_expected[domain]["physical_units"]):
            raise AssertionError(f"{domain}: physical-unit count disagrees")
        if any(len(by_domain_unit[(domain, unit)]) != len(registered_seeds) for unit in unit_ids):
            raise AssertionError(f"{domain}: incomplete seed membership by physical unit")
        observed_points = [
            float(np.mean(by_seed_domain[(seed, domain)])) for seed in registered_seeds
        ]
        for observed, frozen in zip(
            observed_points, domain_expected[domain]["seed_point_estimates"], strict=True
        ):
            close(observed, float(frozen), float(expected["point_tolerance"]))
        point_estimates[domain] = observed_points

    rng = np.random.default_rng(int(expected["bootstrap_seed"]))
    tail = (1.0 - float(expected["confidence_level"])) / 2.0
    intervals: dict[str, list[float]] = {}
    gates: dict[str, dict[str, bool]] = {}
    for domain in observed_domains:
        unit_ids = sorted(unit for observed_domain, unit in by_domain_unit if observed_domain == domain)
        unit_values = np.asarray(
            [np.mean(by_domain_unit[(domain, unit)]) for unit in unit_ids], dtype=float
        )
        means = np.empty(int(expected["bootstrap_samples"]), dtype=float)
        offset = 0
        while offset < len(means):
            count = min(1379, len(means) - offset)
            indices = rng.integers(0, len(unit_values), size=(count, len(unit_values)))
            means[offset : offset + count] = unit_values[indices].mean(axis=1)
            offset += count
        interval = np.quantile(means, [tail, 1.0 - tail])
        frozen_interval = domain_expected[domain]["repeated_seed_interval"]
        close(float(interval[0]), float(frozen_interval[0]), float(expected["interval_tolerance"]))
        close(float(interval[1]), float(frozen_interval[1]), float(expected["interval_tolerance"]))
        intervals[domain] = [float(interval[0]), float(interval[1])]

        points = point_estimates[domain]
        noninferior = bool(
            interval[1] < float(expected["noninferiority_margin"])
            and max(points) <= float(expected["noninferiority_margin"])
        )
        superior = bool(
            interval[1] < float(expected["superiority_interval_upper_limit"])
            and sum(value < 0.0 for value in points)
            >= int(expected["minimum_negative_seeds"])
        )
        if noninferior is not bool(domain_expected[domain]["noninferior"]):
            raise AssertionError(f"{domain}: noninferiority gate disagrees")
        if superior is not bool(domain_expected[domain]["superior"]):
            raise AssertionError(f"{domain}: superiority gate disagrees")
        gates[domain] = {"noninferior": noninferior, "superior": superior}

    all_noninferior = all(row["noninferior"] for row in gates.values())
    any_superior = any(row["superior"] for row in gates.values())
    composite_positive = all_noninferior and any_superior
    if composite_positive is not bool(expected["composite_successor_positive"]):
        raise AssertionError("composite successor gate disagrees")
    return {
        "scope": manifest["scope"],
        "synthetic_program_verification_only": True,
        "point_estimates": point_estimates,
        "repeated_seed_intervals": intervals,
        "gates": gates,
        "all_core_domains_noninferior": all_noninferior,
        "at_least_one_core_domain_superior": any_superior,
        "composite_successor_positive": composite_positive,
        "status": "verified",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify the synthetic three-domain gate and numerical contract."
    )
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--expected", type=Path, default=repository_root() / "configs" / "expected_outputs.json"
    )
    args = parser.parse_args()
    expected = load_json(args.expected)["successor_gate_verification"]
    print(json.dumps(verify_successor(args.results, expected), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

