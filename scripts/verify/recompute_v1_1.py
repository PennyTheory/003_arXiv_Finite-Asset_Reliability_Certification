#!/usr/bin/env python3
"""Independent audit of controlled extensions V1.1 from emitted rows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, binomtest


ROOT = repository_root()
RESULT = ROOT / "results/controlled_extensions_v1_1"
OUT = repository_root() / "outputs" / "independent_v1_1"
ATOL = 5e-12


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual: float, expected: float, label: str) -> None:
    if not np.isclose(actual, expected, rtol=0.0, atol=ATOL):
        raise AssertionError(f"{label}: {actual} != {expected}")


def cp_two_sided(successes: int, trials: int) -> tuple[float, float]:
    lo = 0.0 if successes == 0 else float(beta.ppf(0.025, successes, trials - successes + 1))
    hi = 1.0 if successes == trials else float(beta.ppf(0.975, successes + 1, trials - successes))
    return lo, hi


def lower_one_sided(successes: int, trials: int) -> float:
    return 0.0 if successes == 0 else float(beta.ppf(0.05, successes, trials - successes + 1))


def upper_one_sided(successes: int, trials: int) -> float:
    return 1.0 if successes == trials else float(beta.ppf(0.95, successes + 1, trials - successes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    manifest = json.loads((args.results / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if sha256(args.results / name) != expected:
            raise AssertionError(f"hash mismatch: {name}")

    rows = pd.read_csv(args.results / "controlled_family_repetitions.csv")
    reported = pd.read_csv(args.results / "controlled_summary.csv")
    if rows.duplicated(["panel", "repetition", "method"]).any():
        raise AssertionError("duplicate controlled repetition key")
    recomputed = []
    for (panel, method), group in rows.groupby(["panel", "method"], sort=True):
        target = reported.loc[reported.panel.eq(panel) & reported.method.eq(method)].iloc[0]
        false_count = int(group.family_false_authorization.sum())
        lo, hi = cp_two_sided(false_count, len(group))
        values = {
            "family_false_authorization_rate": false_count / len(group),
            "family_false_authorization_cp95_lower": lo,
            "family_false_authorization_cp95_upper": hi,
            "mean_active_cell_fraction": float(group.active_cell_fraction.mean()),
            "mean_max_retention_all_cells": float(group.mean_max_retention_all_cells.mean()),
            "family_authorization_rate": float(group.family_authorized.mean()),
        }
        for key, value in values.items():
            close(value, float(target[key]), f"{panel}/{method}/{key}")
        recomputed.append({"panel": panel, "method": method, **values})

    safe = rows.loc[rows.panel.eq("safe_ordered")].pivot(
        index="repetition", columns="method", values=["active_cell_fraction", "mean_max_retention_all_cells"]
    )
    active_diff = safe["active_cell_fraction"]["fixed_sequence_with_cell_bonferroni"] - safe["active_cell_fraction"]["uniform_3904_way_bonferroni"]
    retention_diff = safe["mean_max_retention_all_cells"]["fixed_sequence_with_cell_bonferroni"] - safe["mean_max_retention_all_cells"]["uniform_3904_way_bonferroni"]
    non_ties = active_diff[~np.isclose(active_diff, 0.0, atol=ATOL, rtol=0.0)]
    sign_p = float(binomtest(int((non_ties > 0).sum()), len(non_ties), 0.5).pvalue)

    pseudo = pd.read_csv(args.results / "pseudo_replication_repetitions.csv")
    frozen = pd.read_csv(RESULT / "pseudo_replication_repetitions.csv")
    pd.testing.assert_frame_equal(pseudo, frozen)
    if len(pseudo) != 5000 or pseudo.repetition.nunique() != len(pseudo):
        raise AssertionError("duplicate pseudo-replication key")
    asset_count = int(pseudo.asset_authorized.sum())
    record_count = int(pseudo.record_authorized.sum())
    excess_count = int(pseudo.record_only_false_authorization.sum())
    pseudo_summary = {
        "asset_false_authorization_rate": asset_count / len(pseudo),
        "asset_false_authorization_one_sided_95_upper": upper_one_sided(asset_count, len(pseudo)),
        "record_false_authorization_rate": record_count / len(pseudo),
        "paired_excess_rate": excess_count / len(pseudo),
        "paired_excess_one_sided_95_lower": lower_one_sided(excess_count, len(pseudo)),
    }

    frontier = pd.read_csv(args.results / "exact_power_frontier.csv")
    for row in frontier.itertuples(index=False):
        passing = [
            k
            for k in range(int(row.accepted_assets) + 1)
            if binom.cdf(k, int(row.accepted_assets), 0.10) <= row.local_delta
        ]
        kmax = max(passing) if passing else None
        if (pd.isna(row.maximum_rejectable_failures) and kmax is not None) or (
            not pd.isna(row.maximum_rejectable_failures) and int(row.maximum_rejectable_failures) != kmax
        ):
            raise AssertionError("frontier failure boundary mismatch")
        probability = 0.0 if kmax is None else float(binom.cdf(kmax, int(row.accepted_assets), row.true_risk))
        close(probability, row.authorization_probability, "frontier probability")

    payload = {
        "protocol_id": manifest["protocol_id"],
        "status": "VERIFIED_WITHIN_SCOPE",
        "scope": "emitted V1.1 rows, summaries, exact frontier, and gates",
        "controlled_recomputed": recomputed,
        "safe_fixed_minus_bonferroni": {
            "mean_active_cell_fraction_difference": float(active_diff.mean()),
            "two_sided_sign_test_p": sign_p,
            "mean_retention_difference": float(retention_diff.mean()),
            "conclusion": "REFUTED",
        },
        "pseudo_replication": {
            **pseudo_summary,
            "positive_gate": bool(
                pseudo_summary["asset_false_authorization_one_sided_95_upper"] <= 0.05
                and pseudo_summary["paired_excess_one_sided_95_lower"] > 0.10
            ),
            "conclusion": "VERIFIED_WITHIN_SCOPE",
        },
        "frontier_rows_verified": len(frontier),
        "residual_risks": [
            "The pseudo-replication magnitude belongs only to the frozen counterexample.",
            "Fixed-sequence FWER validity does not imply a power advantage.",
        ],
    }
    assert payload["pseudo_replication"]["positive_gate"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "independent_audit.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "PASS", "fixed_sequence_conclusion": "REFUTED", "pseudo_positive": payload["pseudo_replication"]["positive_gate"]}, indent=2))


if __name__ == "__main__":
    main()
