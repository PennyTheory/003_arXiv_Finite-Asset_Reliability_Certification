#!/usr/bin/env python3
"""Independent finite checks for the frozen FAR-C mathematical claims."""
from __future__ import annotations

import argparse
import itertools
import json
from math import ceil, log
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom


from farc_r5.paths import repository_root


OUT = repository_root() / "outputs" / "math_results"
ATOL = 5e-12


def cp_upper(k: int, n: int, delta: float) -> float:
    if n == 0 or k == n:
        return 1.0
    return float(beta.ppf(1 - delta, k + 1, n - k))


def check_cp() -> dict[str, object]:
    minimum_margin = 1.0
    worst = None
    for n in range(1, 101):
        endpoints = np.array([cp_upper(k, n, 0.05) for k in range(n + 1)])
        candidates = np.unique(np.r_[np.linspace(0, 1, 1001), endpoints, np.nextafter(endpoints, 1.0)])
        for p in candidates[(candidates >= 0) & (candidates <= 1)]:
            coverage = float(binom.pmf(np.arange(n + 1), n, p)[endpoints + ATOL >= p].sum())
            margin = coverage - 0.95
            if margin < minimum_margin:
                minimum_margin = margin
                worst = {"n": n, "p": float(p), "coverage": coverage}
            if margin < -ATOL:
                raise AssertionError(f"CP undercoverage: {worst}")
    boundary_checks = 0
    for alpha in (0.01, 0.05, 0.10, 0.20, 0.35):
        for delta in (0.001, 0.01, 0.05, 0.20):
            expected = ceil(log(delta) / log(1 - alpha))
            while cp_upper(0, expected, delta) > alpha:
                expected += 1
            assert cp_upper(0, expected, delta) <= alpha + ATOL
            assert expected == 1 or cp_upper(0, expected - 1, delta) > alpha - ATOL
            boundary_checks += 1
    return {"n_max": 100, "minimum_coverage_margin": minimum_margin, "worst_grid_case": worst, "zero_failure_boundary_checks": boundary_checks}


def partial_orders(n: int):
    off_diagonal = [(i, j) for i in range(n) for j in range(n) if i != j]
    for bits in range(1 << len(off_diagonal)):
        relation = np.eye(n, dtype=bool)
        for bit, (i, j) in enumerate(off_diagonal):
            relation[i, j] = bool(bits & (1 << bit))
        if np.any(relation & relation.T & ~np.eye(n, dtype=bool)):
            continue
        if not np.array_equal((relation[:, :, None] & relation[None, :, :]).any(axis=1) | relation, relation):
            continue
        yield relation


def recurrence(relation: np.ndarray, candidates: tuple[tuple[float, ...], ...]) -> tuple[float, ...]:
    selected = [max(group) for group in candidates]
    while True:
        updated = []
        for i, group in enumerate(candidates):
            upper = min(selected[j] for j in range(len(candidates)) if relation[i, j])
            updated.append(max(value for value in group if value <= upper + ATOL))
        if np.allclose(updated, selected, rtol=0.0, atol=ATOL):
            return tuple(updated)
        selected = updated


def check_fixed_point() -> dict[str, object]:
    levels = (0.0, 0.5, 1.0)
    candidate_types = tuple(group for size in range(1, 4) for group in itertools.combinations(levels, size) if 0.0 in group)
    poset_count = 0
    candidate_systems = 0
    tightening_checks = 0
    for n in range(1, 5):
        for relation in partial_orders(n):
            poset_count += 1
            for candidates in itertools.product(candidate_types, repeat=n):
                candidate_systems += 1
                feasible = [
                    vector
                    for vector in itertools.product(*candidates)
                    if all(vector[i] <= vector[j] + ATOL for i in range(n) for j in range(n) if relation[i, j])
                ]
                coordinate_maximum = tuple(max(vector[i] for vector in feasible) for i in range(n))
                if coordinate_maximum not in feasible:
                    raise AssertionError("feasible set lacks a greatest vector")
                result = recurrence(relation, candidates)
                if result != coordinate_maximum:
                    raise AssertionError("recurrence disagrees with brute-force greatest vector")
                tightened = tuple(tuple(value for value in group if value <= 0.5) or (0.0,) for group in candidates)
                tight_result = recurrence(relation, tightened)
                if any(tight_result[i] > result[i] + ATOL for i in range(n)):
                    raise AssertionError("candidate-set tightening increased the fixed point")
                tightening_checks += 1
    return {"labeled_posets_n_le_4": poset_count, "candidate_systems": candidate_systems, "tightening_checks": tightening_checks}


def check_two_world() -> dict[str, object]:
    checks = 0
    for alpha in np.linspace(0.0, 0.49, 50):
        for tau in np.linspace(0.0, 1.0, 101):
            boundary = 1 - 2 * alpha
            retention = min(1.0, tau / boundary)
            if tau <= boundary:
                correct = retention * (1 - alpha)
                error = retention * alpha
                refusal = 1 - retention
                attained = 0.0 if retention == 0 else error / retention
                expected_error = 0.0 if retention == 0 else alpha
            else:
                correct = (1 + tau) / 2
                error = (1 - tau) / 2
                refusal = 0.0
                attained = error
                expected_error = error
            if abs(correct + error + refusal - 1) > ATOL or abs(attained - expected_error) > ATOL:
                raise AssertionError("invalid sharpness construction")
            constructed_tv = abs(correct - error)
            if abs(constructed_tv - tau) > ATOL:
                raise AssertionError("constructed TV mismatch")
            checks += 1
    return {"constructive_grid_checks": checks}


def check_tv_and_cost() -> dict[str, object]:
    rng = np.random.default_rng(1861304)
    cost_checks = 0
    for _ in range(20_000):
        p = rng.dirichlet(np.ones(5))
        q = rng.dirichlet(np.ones(5))
        cost = rng.uniform(-3, 7, 5)
        width = float(cost.max() - cost.min())
        tv = 0.5 * float(np.abs(p - q).sum())
        if abs(float(p @ cost - q @ cost)) > width * tv + ATOL:
            raise AssertionError("bounded-cost TV inequality failed")
        first = rng.uniform(-3, 7, 5)
        second = rng.uniform(-3, 7, 5)
        regret = first - second
        if abs(float(p @ regret - q @ regret)) > 20 * tv + ATOL:
            raise AssertionError("two-policy regret TV inequality failed")
        cost_checks += 1
    radius_checks = 0
    for categories in range(2, 11):
        constant = 2**categories - 2
        for n in (10, 50, 100, 1000, 10000):
            for delta in (0.001, 0.01, 0.05):
                direct = min(2.0, np.sqrt(2 * (np.log(constant) - np.log(delta)) / n))
                stable = min(2.0, np.sqrt(2 * (categories * log(2) + np.log1p(-2 / 2**categories) - log(delta)) / n))
                if abs(direct - stable) > ATOL:
                    raise AssertionError("Weissman radius factor mismatch")
                radius_checks += 1
    return {"bounded_cost_random_checks": cost_checks, "weissman_radius_checks": radius_checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checks = {
        "T-001_T-002": check_cp(),
        "T-004_T-005": check_fixed_point(),
        "T-006_T-007": check_two_world(),
        "T-008_T-011": check_tv_and_cost(),
    }
    payload = {
        "status": "VERIFIED_WITHIN_SCOPE",
        "production_imports_allowed": False,
        "tolerance": ATOL,
        "checks": checks,
        "assumption_boundary": "Exact binomial coverage requires iid Bernoulli failures conditional on acceptance (or another design that proves the same binomial law); finite exchangeability alone is insufficient.",
        "residual_risks": [
            "Finite enumeration supports but does not replace the written general proofs.",
            "The Weissman guarantee is inherited from the cited inequality and requires a frozen finite category map.",
        ],
    }
    (args.output / "math_recompute.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": payload["status"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
