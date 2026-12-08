#!/usr/bin/env python3
"""Execute the frozen FAR-C T-Rel controlled extensions V1.1."""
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
ROOT = repository_root()
PROTOCOL_PATH = HERE / "configs" / "controlled_extensions_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_reject(failures: np.ndarray, accepted: np.ndarray, alpha: float, delta: float) -> np.ndarray:
    return binom.cdf(failures, accepted, alpha) <= delta


def zero_failure_minimum(alpha: float, delta: float, maximum: int = 100_000) -> int:
    for accepted in range(1, maximum + 1):
        if binom.cdf(0, accepted, alpha) <= delta:
            return accepted
    raise RuntimeError("zero-failure minimum exceeds search range")


def cp_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    lower = 0.0 if successes == 0 else float(beta.ppf(tail, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1.0 - tail, successes + 1, trials - successes))
    return lower, upper


def one_sided_lower(successes: int, trials: int, confidence: float = 0.95) -> float:
    return 0.0 if successes == 0 else float(beta.ppf(1.0 - confidence, successes, trials - successes + 1))


def one_sided_upper(successes: int, trials: int, confidence: float = 0.95) -> float:
    return 1.0 if successes == trials else float(beta.ppf(confidence, successes + 1, trials - successes))


def self_test() -> None:
    assert zero_failure_minimum(0.10, 0.05) == 29
    failures = np.array([0, 1, 2])
    accepted = np.array([29, 29, 29])
    rejected = exact_reject(failures, accepted, 0.10, 0.05)
    assert rejected.tolist() == [True, False, False]
    sequence = np.cumprod(np.array([[True, True, False, True]], dtype=np.int8), axis=1).astype(bool)
    assert sequence.tolist() == [[True, True, False, False]]
    assert cp_interval(0, 100)[0] == 0.0


def controlled_rows(protocol: dict[str, object]) -> tuple[pd.DataFrame, dict[str, object]]:
    alpha = float(protocol["alpha"])
    delta = float(protocol["family_delta"])
    cells = int(protocol["cells"])
    spec = protocol["controlled"]
    repetitions = int(spec["repetitions"])
    n = int(spec["assets_per_cell"])
    seed = int(spec["seed"])
    thresholds = np.round(np.arange(0.0, 3.0 + 0.025, 0.05), 2)
    scores = (np.arange(n, dtype=np.float64) + 0.5) * (3.2 / n)
    accepted_all = np.array([int(np.sum(scores >= threshold)) for threshold in thresholds])
    cell_delta = delta / cells
    bonf_delta = delta / (cells * len(thresholds))
    minimum_sequence = zero_failure_minimum(alpha, cell_delta)
    sequence_mask = accepted_all >= minimum_sequence
    sequence_thresholds = thresholds[sequence_mask][::-1]
    sequence_accepted = accepted_all[sequence_mask][::-1]
    if not len(sequence_thresholds):
        raise RuntimeError("no fixed-sequence threshold can pass with zero failures")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    batch_size = 100
    panel_probabilities = {
        "safe_ordered": 0.035 - (0.033 / 3.2) * scores,
        "unsafe_constant": np.full(n, 0.12),
    }
    for panel, probabilities in panel_probabilities.items():
        for start in range(0, repetitions, batch_size):
            batch = min(batch_size, repetitions - start)
            errors = rng.random((batch, cells, n)) < probabilities[None, None, :]
            high_cumulative = np.cumsum(errors[:, :, ::-1], axis=2)

            sequence_failures = high_cumulative[:, :, sequence_accepted - 1]
            sequence_reject = exact_reject(
                sequence_failures,
                sequence_accepted[None, None, :],
                alpha,
                cell_delta,
            )
            sequence_prefix = np.cumprod(sequence_reject.astype(np.int8), axis=2).astype(bool)
            sequence_retentions = sequence_accepted / n
            sequence_best = np.max(
                np.where(sequence_prefix, sequence_retentions[None, None, :], 0.0),
                axis=2,
            )

            bonf_order = accepted_all - 1
            bonf_failures = high_cumulative[:, :, bonf_order]
            bonf_reject = exact_reject(
                bonf_failures,
                accepted_all[None, None, :],
                alpha,
                bonf_delta,
            )
            bonf_retentions = accepted_all / n
            bonf_best = np.max(
                np.where(bonf_reject, bonf_retentions[None, None, :], 0.0),
                axis=2,
            )

            for offset in range(batch):
                repetition = start + offset
                for method, best in (
                    ("fixed_sequence_with_cell_bonferroni", sequence_best[offset]),
                    ("uniform_3904_way_bonferroni", bonf_best[offset]),
                ):
                    active = best > 0
                    rows.append(
                        {
                            "panel": panel,
                            "repetition": repetition,
                            "method": method,
                            "family_authorized": bool(active.any()),
                            "family_false_authorization": bool(panel == "unsafe_constant" and active.any()),
                            "active_cells": int(active.sum()),
                            "active_cell_fraction": float(active.mean()),
                            "mean_max_retention_all_cells": float(best.mean()),
                            "mean_max_retention_active_cells": float(best[active].mean()) if active.any() else 0.0,
                        }
                    )
    design = {
        "threshold_count": len(thresholds),
        "fixed_sequence_testable_threshold_count": int(sequence_mask.sum()),
        "fixed_sequence_first_threshold": float(sequence_thresholds[0]),
        "fixed_sequence_first_accepted": int(sequence_accepted[0]),
        "fixed_sequence_zero_failure_minimum": minimum_sequence,
        "cell_delta": cell_delta,
        "bonferroni_delta": bonf_delta,
    }
    return pd.DataFrame(rows), design


def summarize_controlled(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for (panel, method), group in rows.groupby(["panel", "method"], sort=True):
        false_count = int(group.family_false_authorization.sum())
        lower, upper = cp_interval(false_count, len(group))
        summaries.append(
            {
                "panel": panel,
                "method": method,
                "repetitions": len(group),
                "family_false_authorizations": false_count,
                "family_false_authorization_rate": false_count / len(group),
                "family_false_authorization_cp95_lower": lower,
                "family_false_authorization_cp95_upper": upper,
                "mean_active_cell_fraction": float(group.active_cell_fraction.mean()),
                "mean_max_retention_all_cells": float(group.mean_max_retention_all_cells.mean()),
                "family_authorization_rate": float(group.family_authorized.mean()),
            }
        )
    summary = pd.DataFrame(summaries)
    safe = rows.loc[rows.panel.eq("safe_ordered")].pivot(
        index="repetition", columns="method", values=["active_cell_fraction", "mean_max_retention_all_cells"]
    )
    active_diff = safe["active_cell_fraction"]["fixed_sequence_with_cell_bonferroni"] - safe["active_cell_fraction"]["uniform_3904_way_bonferroni"]
    retention_diff = safe["mean_max_retention_all_cells"]["fixed_sequence_with_cell_bonferroni"] - safe["mean_max_retention_all_cells"]["uniform_3904_way_bonferroni"]
    non_ties = active_diff[~np.isclose(active_diff, 0.0, rtol=0.0, atol=5e-12)]
    positives = int((non_ties > 0).sum())
    sign_p = float(binomtest(positives, len(non_ties), 0.5, alternative="two-sided").pvalue) if len(non_ties) else 1.0
    unsafe_fixed = summary.loc[
        summary.panel.eq("unsafe_constant")
        & summary.method.eq("fixed_sequence_with_cell_bonferroni")
    ].iloc[0]
    gates = {
        "unsafe_fixed_sequence_cp95_upper_le_0_05": bool(unsafe_fixed.family_false_authorization_cp95_upper <= 0.05),
        "safe_mean_active_cell_fraction_difference": float(active_diff.mean()),
        "safe_active_cell_fraction_difference_ge_0_10": bool(active_diff.mean() >= 0.10),
        "safe_active_cell_fraction_sign_test_p": sign_p,
        "safe_active_cell_fraction_sign_test_p_lt_0_05": bool(sign_p < 0.05),
        "safe_mean_retention_difference": float(retention_diff.mean()),
        "safe_mean_retention_difference_ge_0_10": bool(retention_diff.mean() >= 0.10),
    }
    return summary, gates


def pseudo_replication(protocol: dict[str, object]) -> tuple[pd.DataFrame, dict[str, object]]:
    alpha = float(protocol["alpha"])
    delta = float(protocol["family_delta"])
    spec = protocol["pseudo_replication"]
    repetitions = int(spec["repetitions"])
    assets = int(spec["assets"])
    records = int(spec["records_per_asset"])
    risk = float(spec["true_asset_risk"])
    rng = np.random.default_rng(int(spec["seed"]))
    failures = rng.binomial(assets, risk, repetitions)
    asset_authorized = exact_reject(failures, np.full(repetitions, assets), alpha, delta)
    record_failures = failures * records
    record_n = assets * records
    record_authorized = exact_reject(record_failures, np.full(repetitions, record_n), alpha, delta)
    frame = pd.DataFrame(
        {
            "repetition": np.arange(repetitions),
            "asset_failures": failures,
            "asset_authorized": asset_authorized,
            "record_failures": record_failures,
            "record_rows": record_n,
            "record_authorized": record_authorized,
            "record_only_false_authorization": record_authorized & ~asset_authorized,
        }
    )
    asset_count = int(asset_authorized.sum())
    record_count = int(record_authorized.sum())
    excess_count = int(frame.record_only_false_authorization.sum())
    summary = {
        "repetitions": repetitions,
        "asset_false_authorizations": asset_count,
        "asset_false_authorization_rate": asset_count / repetitions,
        "asset_false_authorization_one_sided_95_upper": one_sided_upper(asset_count, repetitions),
        "record_false_authorizations": record_count,
        "record_false_authorization_rate": record_count / repetitions,
        "record_only_excess_count": excess_count,
        "paired_excess_rate": excess_count / repetitions,
        "paired_excess_one_sided_95_lower": one_sided_lower(excess_count, repetitions),
    }
    summary["asset_upper_le_0_05"] = bool(summary["asset_false_authorization_one_sided_95_upper"] <= 0.05)
    summary["paired_excess_lower_gt_0_10"] = bool(summary["paired_excess_one_sided_95_lower"] > 0.10)
    return frame, summary


def exact_frontier(protocol: dict[str, object]) -> pd.DataFrame:
    alpha = float(protocol["alpha"])
    delta = float(protocol["family_delta"])
    cells = int(protocol["cells"])
    spec = protocol["exact_frontier"]
    budgets = {
        "single_policy": delta,
        "fixed_sequence_cell_budget": delta / cells,
        "uniform_3904_way_bonferroni": delta / (cells * 61),
    }
    rows = []
    for accepted in spec["accepted_assets"]:
        for true_risk in spec["true_risks"]:
            for method, local_delta in budgets.items():
                passing = [k for k in range(int(accepted) + 1) if binom.cdf(k, int(accepted), alpha) <= local_delta]
                kmax = max(passing) if passing else None
                probability = 0.0 if kmax is None else float(binom.cdf(kmax, int(accepted), float(true_risk)))
                rows.append(
                    {
                        "method": method,
                        "accepted_assets": int(accepted),
                        "true_risk": float(true_risk),
                        "risk_regime": "certification_power" if true_risk <= alpha else "false_authorization",
                        "local_delta": local_delta,
                        "maximum_rejectable_failures": kmax,
                        "authorization_probability": probability,
                    }
                )
    return pd.DataFrame(rows)


def execute(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"immutable formal output already exists: {output}")
    protocol = json.loads(PROTOCOL_PATH.read_text())
    if protocol["protocol_id"] != "FARC-R5-TREL-EXTENSIONS-V1.1":
        raise RuntimeError("unexpected protocol identity")
    output.mkdir(parents=True)
    try:
        controlled, design = controlled_rows(protocol)
        controlled_summary, controlled_gates = summarize_controlled(controlled)
        pseudo_rows, pseudo_summary = pseudo_replication(protocol)
        frontier = exact_frontier(protocol)

        controlled.to_csv(output / "controlled_family_repetitions.csv", index=False)
        controlled_summary.to_csv(output / "controlled_summary.csv", index=False)
        pseudo_rows.to_csv(output / "pseudo_replication_repetitions.csv", index=False)
        frontier.to_csv(output / "exact_power_frontier.csv", index=False)
        gates = {
            "protocol_id": protocol["protocol_id"],
            "controlled_design": design,
            "controlled_gates": controlled_gates,
            "pseudo_replication": pseudo_summary,
        }
        gates["positive_result_gate"] = bool(
            all(
                [
                    controlled_gates["unsafe_fixed_sequence_cp95_upper_le_0_05"],
                    controlled_gates["safe_active_cell_fraction_difference_ge_0_10"],
                    controlled_gates["safe_active_cell_fraction_sign_test_p_lt_0_05"],
                    controlled_gates["safe_mean_retention_difference_ge_0_10"],
                    pseudo_summary["asset_upper_le_0_05"],
                    pseudo_summary["paired_excess_lower_gt_0_10"],
                ]
            )
        )
        (output / "positive_gates.json").write_text(json.dumps(gates, indent=2, sort_keys=True) + "\n")
        generated = [
            output / "controlled_family_repetitions.csv",
            output / "controlled_summary.csv",
            output / "pseudo_replication_repetitions.csv",
            output / "exact_power_frontier.csv",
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
        return
    if args.output is None:
        parser.error("--output is required unless --self-test is used")
    execute(args.output)


if __name__ == "__main__":
    main()
