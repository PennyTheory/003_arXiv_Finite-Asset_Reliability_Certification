#!/usr/bin/env python3
"""Execute the frozen Holm V2 controlled comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, binomtest


HERE = repository_root()
PROTOCOL_PATH = HERE / "configs" / "holm_v2_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def holm_mask(pvalues: np.ndarray, delta: float) -> np.ndarray:
    order = np.argsort(pvalues, axis=1, kind="stable")
    ordered = np.take_along_axis(pvalues, order, axis=1)
    m = pvalues.shape[1]
    critical = delta / (m - np.arange(m))
    ordered_reject = np.cumprod((ordered <= critical).astype(np.int8), axis=1).astype(bool)
    rejected = np.zeros_like(ordered_reject)
    np.put_along_axis(rejected, order, ordered_reject, axis=1)
    return rejected


def cp_interval(successes: int, trials: int) -> tuple[float, float]:
    lo = 0.0 if successes == 0 else float(beta.ppf(0.025, successes, trials - successes + 1))
    hi = 1.0 if successes == trials else float(beta.ppf(0.975, successes + 1, trials - successes))
    return lo, hi


def self_test() -> None:
    p = np.array([[0.001, 0.012, 0.20, 0.90], [0.90, 0.80, 0.70, 0.60]])
    holm = holm_mask(p, 0.05)
    bonf = p <= 0.05 / p.shape[1]
    assert np.all(~bonf | holm)
    assert holm[0].tolist() == [True, True, False, False]
    assert not holm[1].any()


def execute(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"immutable formal output already exists: {output}")
    protocol = json.loads(PROTOCOL_PATH.read_text())
    if protocol["protocol_id"] != "FARC-R5-TREL-HOLM-V2":
        raise RuntimeError("unexpected protocol identity")
    output.mkdir(parents=True)
    try:
        alpha = float(protocol["alpha"])
        delta = float(protocol["family_delta"])
        cells = int(protocol["cells"])
        n = int(protocol["assets_per_cell"])
        repetitions = int(protocol["repetitions_per_panel"])
        thresholds = np.round(np.arange(0.0, 3.0 + 0.025, 0.05), 2)
        scores = (np.arange(n, dtype=np.float64) + 0.5) * (3.2 / n)
        accepted = np.array([int(np.sum(scores >= threshold)) for threshold in thresholds])
        m = cells * len(thresholds)
        rng = np.random.default_rng(int(protocol["seed"]))
        panels = {
            "safe_ordered": 0.035 - (0.033 / 3.2) * scores,
            "unsafe_boundary": np.full(n, 0.1001),
            "unsafe_clear": np.full(n, 0.12),
        }
        family_rows: list[dict[str, object]] = []
        cell_rows: list[dict[str, object]] = []
        containment_failures = 0
        batch_size = 40
        for panel, probabilities in panels.items():
            for start in range(0, repetitions, batch_size):
                batch = min(batch_size, repetitions - start)
                errors = rng.random((batch, cells, n)) < probabilities[None, None, :]
                cumulative = np.cumsum(errors[:, :, ::-1], axis=2)
                failure_counts = cumulative[:, :, accepted - 1]
                pvalues = binom.cdf(failure_counts, accepted[None, None, :], alpha)
                flat = pvalues.reshape(batch, m)
                holm = holm_mask(flat, delta).reshape(batch, cells, len(thresholds))
                bonf = (flat <= delta / m).reshape(batch, cells, len(thresholds))
                containment_failures += int(np.any(bonf & ~holm, axis=(1, 2)).sum())
                retentions = accepted / n
                best = {
                    "holm_step_down": np.max(np.where(holm, retentions[None, None, :], 0.0), axis=2),
                    "uniform_3904_way_bonferroni": np.max(np.where(bonf, retentions[None, None, :], 0.0), axis=2),
                }
                rejection_counts = {
                    "holm_step_down": holm.sum(axis=(1, 2)),
                    "uniform_3904_way_bonferroni": bonf.sum(axis=(1, 2)),
                }
                for offset in range(batch):
                    repetition = start + offset
                    for method in ("holm_step_down", "uniform_3904_way_bonferroni"):
                        values = best[method][offset]
                        active = values > 0
                        false_authorization = bool(panel.startswith("unsafe") and active.any())
                        family_rows.append(
                            {
                                "panel": panel,
                                "repetition": repetition,
                                "method": method,
                                "family_authorized": bool(active.any()),
                                "family_false_authorization": false_authorization,
                                "rejected_policies": int(rejection_counts[method][offset]),
                                "active_cells": int(active.sum()),
                                "active_cell_fraction": float(active.mean()),
                                "mean_max_retention_all_cells": float(values.mean()),
                            }
                        )
                        for cell_id, retention in enumerate(values):
                            cell_rows.append(
                                {
                                    "panel": panel,
                                    "repetition": repetition,
                                    "method": method,
                                    "cell_id": cell_id,
                                    "maximum_authorized_retention": float(retention),
                                }
                            )
        families = pd.DataFrame(family_rows)
        cell_frame = pd.DataFrame(cell_rows)
        summaries = []
        for (panel, method), group in families.groupby(["panel", "method"], sort=True):
            false_count = int(group.family_false_authorization.sum())
            lo, hi = cp_interval(false_count, len(group))
            summaries.append(
                {
                    "panel": panel,
                    "method": method,
                    "repetitions": len(group),
                    "family_false_authorizations": false_count,
                    "family_false_authorization_rate": false_count / len(group),
                    "family_false_authorization_cp95_lower": lo,
                    "family_false_authorization_cp95_upper": hi,
                    "mean_rejected_policies": float(group.rejected_policies.mean()),
                    "mean_active_cell_fraction": float(group.active_cell_fraction.mean()),
                    "mean_max_retention_all_cells": float(group.mean_max_retention_all_cells.mean()),
                }
            )
        summary = pd.DataFrame(summaries)
        safe = families.loc[families.panel.eq("safe_ordered")].pivot(
            index="repetition", columns="method", values=["active_cell_fraction", "mean_max_retention_all_cells"]
        )
        differences = {}
        for measure in ("active_cell_fraction", "mean_max_retention_all_cells"):
            diff = safe[measure]["holm_step_down"] - safe[measure]["uniform_3904_way_bonferroni"]
            non_ties = diff[~np.isclose(diff, 0.0, rtol=0.0, atol=5e-12)]
            positives = int((non_ties > 0).sum())
            pvalue = float(binomtest(positives, len(non_ties), 0.5).pvalue) if len(non_ties) else 1.0
            differences[measure] = {
                "mean_difference": float(diff.mean()),
                "minimum_difference": float(diff.min()),
                "positive_families": positives,
                "negative_families": int((non_ties < 0).sum()),
                "ties": int(len(diff) - len(non_ties)),
                "two_sided_sign_test_p": pvalue,
            }
        unsafe_gates = {}
        for panel in ("unsafe_boundary", "unsafe_clear"):
            row = summary.loc[summary.panel.eq(panel) & summary.method.eq("holm_step_down")].iloc[0]
            unsafe_gates[panel] = {
                "point_estimate": float(row.family_false_authorization_rate),
                "cp95_upper": float(row.family_false_authorization_cp95_upper),
                "point_le_0_05": bool(row.family_false_authorization_rate <= 0.05),
                "upper_le_0_06": bool(row.family_false_authorization_cp95_upper <= 0.06),
            }
        gates = {
            "protocol_id": protocol["protocol_id"],
            "holm_contains_bonferroni_every_family": containment_failures == 0,
            "containment_failures": containment_failures,
            "unsafe": unsafe_gates,
            "safe_differences": differences,
        }
        gates["positive_result_gate"] = bool(
            gates["holm_contains_bonferroni_every_family"]
            and all(item["point_le_0_05"] and item["upper_le_0_06"] for item in unsafe_gates.values())
            and differences["active_cell_fraction"]["mean_difference"] >= 0.01
            and differences["mean_max_retention_all_cells"]["mean_difference"] >= 0.01
            and differences["active_cell_fraction"]["two_sided_sign_test_p"] < 0.05
            and differences["mean_max_retention_all_cells"]["two_sided_sign_test_p"] < 0.05
        )

        families.to_csv(output / "family_repetitions.csv", index=False)
        cell_frame.to_csv(output / "cell_maximum_retentions.csv", index=False)
        summary.to_csv(output / "summary.csv", index=False)
        (output / "positive_gates.json").write_text(json.dumps(gates, indent=2, sort_keys=True) + "\n")
        generated = [
            output / "family_repetitions.csv",
            output / "cell_maximum_retentions.csv",
            output / "summary.csv",
            output / "positive_gates.json",
        ]
        manifest = {
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "positive_result_gate": gates["positive_result_gate"],
            "files": {path.name: sha256(path) for path in generated},
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    except Exception as exc:
        (output / "FAILED_RUN.json").write_text(json.dumps({"error_type": type(exc).__name__, "error": str(exc)}, indent=2) + "\n")
        raise
    print(json.dumps(manifest, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("self-test: VERIFIED_WITHIN_SCOPE")
    else:
        if args.output is None:
            parser.error("--output is required")
        execute(args.output)


if __name__ == "__main__":
    main()
