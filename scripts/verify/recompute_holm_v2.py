#!/usr/bin/env python3
"""Independent seed regeneration and row audit for Holm V2."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, binomtest


ROOT = repository_root()
RESULT = ROOT / "results/holm_v2"
PROTOCOL = ROOT / "configs/holm_v2_protocol.json"
OUT = repository_root() / "outputs" / "independent_holm_v2"
ATOL = 5e-12


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_holm(pvalues: np.ndarray, delta: float) -> np.ndarray:
    """Straightforward per-family implementation, separate from production."""
    rejected = np.zeros_like(pvalues, dtype=bool)
    m = pvalues.shape[1]
    for family_index, family in enumerate(pvalues):
        order = np.argsort(family, kind="stable")
        stop = 0
        for rank, hypothesis in enumerate(order):
            if family[hypothesis] <= delta / (m - rank):
                stop += 1
            else:
                break
        rejected[family_index, order[:stop]] = True
    return rejected


def cp_interval(successes: int, trials: int) -> tuple[float, float]:
    lo = 0.0 if successes == 0 else float(beta.ppf(0.025, successes, trials - successes + 1))
    hi = 1.0 if successes == trials else float(beta.ppf(0.975, successes + 1, trials - successes))
    return lo, hi


def close_array(actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    if not np.allclose(actual, expected, rtol=0.0, atol=ATOL):
        difference = float(np.max(np.abs(actual - expected)))
        raise AssertionError(f"{label}: maximum difference {difference}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, default=ROOT / "outputs" / "holm_v2")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    manifest = json.loads((RESULT / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if sha256(RESULT / name) != expected:
            raise AssertionError(f"hash mismatch: {name}")
    if sha256(PROTOCOL) != manifest["protocol_sha256"]:
        raise AssertionError("Holm protocol hash mismatch")
    if not args.generated.exists():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/controlled/run_holm_v2.py"),
             "--output", str(args.generated)],
            check=True,
        )
    generated_manifest = json.loads((args.generated / "manifest.json").read_text())
    assert generated_manifest["protocol_sha256"] == manifest["protocol_sha256"]
    for name, expected in generated_manifest["files"].items():
        assert sha256(args.generated / name) == expected, f"generated Holm hash mismatch: {name}"
    protocol = json.loads(PROTOCOL.read_text())
    families = pd.read_csv(args.generated / "family_repetitions.csv")
    pd.testing.assert_frame_equal(families, pd.read_csv(RESULT / "family_repetitions.csv"), atol=ATOL, rtol=0)
    cells_out = pd.read_csv(args.generated / "cell_maximum_retentions.csv")
    if families.duplicated(["panel", "repetition", "method"]).any():
        raise AssertionError("duplicate family key")
    if cells_out.duplicated(["panel", "repetition", "method", "cell_id"]).any():
        raise AssertionError("duplicate cell key")

    alpha = float(protocol["alpha"])
    delta = float(protocol["family_delta"])
    cell_count = int(protocol["cells"])
    n = int(protocol["assets_per_cell"])
    repetitions = int(protocol["repetitions_per_panel"])
    thresholds = np.round(np.arange(0.0, 3.0 + 0.025, 0.05), 2)
    scores = (np.arange(n) + 0.5) * (3.2 / n)
    accepted = np.array([(scores >= threshold).sum() for threshold in thresholds])
    retentions = accepted / n
    hypothesis_count = cell_count * len(thresholds)
    panels = {
        "safe_ordered": 0.035 - (0.033 / 3.2) * scores,
        "unsafe_boundary": np.full(n, 0.1001),
        "unsafe_clear": np.full(n, 0.12),
    }
    expected_family_rows = len(panels) * repetitions * len(protocol["methods"])
    assert len(families) == expected_family_rows
    assert len(cells_out) == expected_family_rows * cell_count
    rng = np.random.default_rng(int(protocol["seed"]))
    verified_families = 0
    verified_cell_rows = 0
    containment_failures = 0
    batch_size = 40
    for panel, probabilities in panels.items():
        family_panel = families.loc[families.panel.eq(panel)].set_index(["repetition", "method"])
        cell_panel = cells_out.loc[cells_out.panel.eq(panel)].set_index(["repetition", "method", "cell_id"])
        for start in range(0, repetitions, batch_size):
            batch = min(batch_size, repetitions - start)
            errors = rng.random((batch, cell_count, n)) < probabilities[None, None, :]
            cumulative = np.cumsum(errors[:, :, ::-1], axis=2)
            failures = cumulative[:, :, accepted - 1]
            pvalues = binom.cdf(failures, accepted[None, None, :], alpha).reshape(batch, hypothesis_count)
            holm = independent_holm(pvalues, delta).reshape(batch, cell_count, len(thresholds))
            bonf = (pvalues <= delta / hypothesis_count).reshape(batch, cell_count, len(thresholds))
            containment_failures += int(np.any(bonf & ~holm, axis=(1, 2)).sum())
            best = {
                "holm_step_down": np.max(np.where(holm, retentions[None, None, :], 0.0), axis=2),
                "uniform_3904_way_bonferroni": np.max(np.where(bonf, retentions[None, None, :], 0.0), axis=2),
            }
            counts = {
                "holm_step_down": holm.sum(axis=(1, 2)),
                "uniform_3904_way_bonferroni": bonf.sum(axis=(1, 2)),
            }
            for offset in range(batch):
                repetition = start + offset
                for method in best:
                    values = best[method][offset]
                    active = values > 0
                    row = family_panel.loc[(repetition, method)]
                    if int(row.rejected_policies) != int(counts[method][offset]):
                        raise AssertionError("rejected-policy count mismatch")
                    close_array(
                        np.array([row.active_cell_fraction, row.mean_max_retention_all_cells]),
                        np.array([active.mean(), values.mean()]),
                        "family aggregates",
                    )
                    assert int(row.active_cells) == active.sum()
                    assert row.family_authorized == active.any()
                    assert row.family_false_authorization == (panel.startswith("unsafe") and active.any())
                    expected_cells = cell_panel.loc[(repetition, method)].sort_index()
                    np.testing.assert_array_equal(expected_cells.index.to_numpy(), np.arange(cell_count))
                    close_array(expected_cells.maximum_authorized_retention.to_numpy(), values, "cell maximum retention")
                    verified_families += 1
                    verified_cell_rows += len(values)

    reported_summary = pd.read_csv(RESULT / "summary.csv")
    summary_checks = []
    for (panel, method), group in families.groupby(["panel", "method"], sort=True):
        target = reported_summary.loc[reported_summary.panel.eq(panel) & reported_summary.method.eq(method)].iloc[0]
        count = int(group.family_false_authorization.sum())
        lo, hi = cp_interval(count, len(group))
        values = {
            "family_false_authorization_rate": count / len(group),
            "family_false_authorization_cp95_lower": lo,
            "family_false_authorization_cp95_upper": hi,
            "mean_rejected_policies": float(group.rejected_policies.mean()),
            "mean_active_cell_fraction": float(group.active_cell_fraction.mean()),
            "mean_max_retention_all_cells": float(group.mean_max_retention_all_cells.mean()),
        }
        for key, value in values.items():
            close_array(np.array([value]), np.array([target[key]]), key)
        summary_checks.append({"panel": panel, "method": method, **values})

    safe = families.loc[families.panel.eq("safe_ordered")].pivot(
        index="repetition", columns="method", values=["active_cell_fraction", "mean_max_retention_all_cells"]
    )
    differences = {}
    for measure in ("active_cell_fraction", "mean_max_retention_all_cells"):
        diff = safe[measure].holm_step_down - safe[measure].uniform_3904_way_bonferroni
        non_ties = diff[~np.isclose(diff, 0.0, rtol=0.0, atol=ATOL)]
        pvalue = float(binomtest(int((non_ties > 0).sum()), len(non_ties), 0.5).pvalue)
        differences[measure] = {"mean_difference": float(diff.mean()), "minimum_difference": float(diff.min()), "sign_test_p": pvalue}

    release_retention = pd.read_csv(RESULT / "cell_maximum_retention_summary.csv").set_index("method")
    assert set(release_retention.index) == set(protocol["methods"]) and len(release_retention) == 2
    for method in protocol["methods"]:
        mean = safe["mean_max_retention_all_cells"][method].mean()
        close_array(np.array([mean]), np.array([release_retention.loc[method, "mean_max_retention_all_cells"]]), method)
    retention_gain = differences["mean_max_retention_all_cells"]["mean_difference"]
    assert round(retention_gain, 5) == 0.01171
    assert all(item["minimum_difference"] >= -ATOL for item in differences.values())
    assert all(item["sign_test_p"] < 0.05 for item in differences.values())

    payload = {
        "protocol_id": protocol["protocol_id"],
        "status": "VERIFIED_WITHIN_SCOPE",
        "method": "independent seed regeneration plus emitted-row comparison",
        "verified_family_rows": verified_families,
        "verified_cell_rows": verified_cell_rows,
        "containment_failures": containment_failures,
        "summary_checks": summary_checks,
        "safe_differences": differences,
        "positive_result_gate": bool(
            containment_failures == 0
            and differences["active_cell_fraction"]["mean_difference"] >= 0.01
            and differences["mean_max_retention_all_cells"]["mean_difference"] >= 0.01
            and all(
                row["family_false_authorization_rate"] <= 0.05
                and row["family_false_authorization_cp95_upper"] <= 0.06
                for row in summary_checks
                if row["panel"].startswith("unsafe") and row["method"] == "holm_step_down"
            )
        ),
        "residual_risks": [
            "The controlled gain is specific to the frozen family and generator.",
            "Holm is established prior art and is not a novel theorem contribution.",
            "Real-data use still requires a fixed registry and physical-unit-valid p-values.",
        ],
    }
    assert payload["positive_result_gate"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "independent_audit.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "status": "PASS",
        "verified_family_rows": verified_families,
        "verified_cell_rows": verified_cell_rows,
        "retention_gain": retention_gain,
        "manuscript_retention_gain": round(retention_gain, 5),
    }, indent=2))


if __name__ == "__main__":
    main()
