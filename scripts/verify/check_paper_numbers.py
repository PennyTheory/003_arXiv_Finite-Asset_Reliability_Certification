from __future__ import annotations

import argparse
import csv
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from farc_r5.paths import repository_root

ROOT = repository_root()
TRACE = ROOT / "configs" / "numeric_traceability.tsv"
TABLE_8 = {
    "battery": (111, [-0.022523, -0.020270, -0.032883, -0.042793], [-0.041779, -0.017117], True),
    "bearing": (32, [0.001563, -0.004688, -0.004688, 0.0], [-0.009375, 0.006250], False),
    "milling": (14, [-0.013842, 0.001099, -0.010007, -0.009959], [-0.015127, -0.001719], True),
}


def read_json(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def read_rows(relative: str) -> list[dict[str, str]]:
    with (ROOT / relative).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(actual: float, expected: float, tolerance: float = 1e-6) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tolerance):
        raise AssertionError(f"expected {expected}, observed {actual}")


def check_claim(trace_id: str) -> None:
    if trace_id == "N001":
        cells = read_rows("results/controlled_factorial_v2/cell_certificates.csv")
        raw = read_rows("results/controlled_factorial_v2/raw_monotonicity_audit.csv")
        assert len(cells) == 64 and sum(r["policy_active"] == "True" for r in cells) == 30
        assert sum(r["violation"] == "True" for r in raw) == 15
    elif trace_id == "N002":
        rows = read_rows("results/controlled_cost_v2/cell_cost_certificates.csv")
        assert sum(r["cost_benefit_certified"] == "True" for r in rows) == 22
    elif trace_id in {"N003", "N004", "N005"}:
        names = {"N003": "FAR-C simultaneous fixed registry", "N004": "uncorrected threshold selection", "N005": "empirical abstention without risk bound"}
        reported = {r["method"]: float(r["false_authorization_rate"]) for r in read_rows("results/method_comparison_v2/selection_comparison.csv")}
        expected, lower, upper = {
            "N003": (0.005, 0.0030567, 0.0077116),
            "N004": (0.05325, 0.0464953, 0.0606662),
            "N005": (0.64325, 0.6281793, 0.6581112),
        }[trace_id]
        close(reported[names[trace_id]], expected, 1e-12)
        repeats = [r for r in read_rows("results/method_comparison_v2/selection_repetitions.csv")
                   if r["method"] == names[trace_id]]
        assert len(repeats) == 4000 and len({r["repetition"] for r in repeats}) == 4000
        close(sum(r["false_authorization"] == "True" for r in repeats) / len(repeats), expected, 1e-12)
        evidence = read_json("results/independent/independent_recompute.json")
        comparison = next(c for c in evidence["checks"] if c["id"] == "IR-METHOD-COMPARISON")
        interval = next(r for r in comparison["details"] if r["method"] == names[trace_id])
        close(interval["false_authorization_rate"], expected, 1e-12)
        close(interval["false_authorization_cp95_lower"], lower, 5e-8)
        close(interval["false_authorization_cp95_upper"], upper, 5e-8)
    elif trace_id == "N006":
        policy = read_rows("results/hairlab_frontier_v2/policy_calibration_cells.csv")
        locked = read_rows("results/hairlab_frontier_v2/locked_evaluation_cells.csv")
        for cells, role, expected in ((policy, "policy_calibration", 20), (locked, "locked_evaluation", 15)):
            assert len(cells) == len({r["cell_id"] for r in cells}) == expected
            assert all(r["role"] == role and r["acted"] == "True" and r["failure"] == "False" for r in cells)
        assert {r["cell_id"] for r in policy}.isdisjoint(r["cell_id"] for r in locked)
    elif trace_id == "N007":
        summary = read_json("results/hairlab_frontier_v2/summary.json")
        close(summary["policy_certificate"]["risk_upper"], 0.1391083)
        close(summary["evaluation_summary"]["risk_upper"], 0.1810363)
    elif trace_id in {"N008", "N009"}:
        summary = read_json("results/controlled_extensions_v1_1/positive_gates.json")["pseudo_replication"]
        values = (summary["asset_false_authorization_rate"], summary["record_false_authorization_rate"], summary["paired_excess_rate"], summary["paired_excess_one_sided_95_lower"])
        assert all(math.isclose(a, b, rel_tol=0, abs_tol=1e-7) for a, b in zip(values, (0.0044, 0.2828, 0.2784, 0.2679714), strict=True))
    elif trace_id in {"N010", "N011", "N012"}:
        gates = read_json("results/holm_v2/positive_gates.json")
        if trace_id == "N010": close(gates["safe_differences"]["active_cell_fraction"]["mean_difference"], 0.01148828125, 1e-12)
        if trace_id == "N011":
            rows = read_rows("results/holm_v2/cell_maximum_retention_summary.csv")
            vals = {r["method"]: float(r["mean_max_retention_all_cells"]) for r in rows}
            close(vals["holm_step_down"] - vals["uniform_3904_way_bonferroni"], 0.01171002197, 1e-11)
        if trace_id == "N012":
            unsafe = gates["unsafe"]["unsafe_boundary"]
            close(unsafe["point_estimate"], 0.00275, 1e-12)
            close(unsafe["cp95_upper"], 0.00491517, 1e-8)
    elif trace_id == "N013":
        summary = read_json("results/real_data_v1/uconn_policy_calibration_v1_1/calibration_summary.json")
        assert summary["physical_cells"] == 15 and summary["failures"] == 0
        close(summary["exact_lower_tail_pvalue_at_target"], 0.03518437)
        close(summary["cp95_one_sided_upper"], 0.18103627)
    elif trace_id == "N014":
        summary = read_json("results/real_data_v1/uconn_locked_evaluation_v1/locked_summary.json")
        assert summary["physical_cells"] == 15 and summary["enhanced_failures"] == 0
        close(summary["exact_lower_tail_pvalue_at_target"], 0.03518437)
        close(summary["enhanced_cp95_one_sided_upper"], 0.18103627)
    # Incremental DCIR diagnostic values are outside the manuscript.
    elif trace_id == "N015":
        summary = read_json("results/real_data_v1/uconn_locked_evaluation_v1/locked_summary.json")
        close(summary["anchor_median_absolute_error_ah"], 0.00787545)
        close(summary["enhanced_median_absolute_error_ah"], 0.00542868)
        close(summary["median_absolute_error_improvement_ah"], 0.00244677)
        assert summary["incremental_value_positive_gate"] is False
    elif trace_id == "N016":
        close(read_json("results/real_data_v1/uconn_locked_evaluation_v1/locked_summary.json")["wilcoxon_two_sided_exact_pvalue"], 0.7197265625, 1e-12)
    elif trace_id in {"N017", "N018", "N019"}:
        domain = {"N017": "battery", "N018": "bearing", "N019": "milling"}[trace_id]
        sensitivity = read_json("results/integrated/SEED_SENSITIVITY.json")
        effect = next(r for r in sensitivity["repeated_seed_effects"] if r["domain"] == domain)
        seeds = [next(e for e in run["effects"] if e["domain"] == domain)["protected_enhanced_minus_anchor"] for run in sensitivity["seeds"]]
        units, seed_points, interval, superior = TABLE_8[domain]
        assert effect["physical_units"] == units and effect["seed_count"] == len(seed_points)
        for actual, target in zip(seeds, seed_points, strict=True):
            assert Decimal(str(actual)).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP) == Decimal(str(target))
        for actual, target in zip(effect["unit_cluster_bootstrap_interval"], interval, strict=True):
            assert Decimal(str(actual)).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP) == Decimal(str(target))
        gate = next(r for r in sensitivity["prospective_robustness"] if r["domain"] == domain)
        assert gate["noninferiority_pass"] is True and gate["superiority_pass"] is superior
    elif trace_id == "N020":
        sensitivity = read_json("results/integrated/SEED_SENSITIVITY.json")
        assert sensitivity["all_core_domains_noninferior"] is True
        assert sensitivity["at_least_one_core_domain_superior"] is True
    elif trace_id == "N021":
        independent = read_json("results/integrated/INDEPENDENT_SEED_SENSITIVITY.json")
        close(independent["maximum_seed_point_error"], 1.3877787807814457e-17, 1e-16)
        close(independent["maximum_repeated_seed_error"], 0.0, 1e-15)
    else:
        raise AssertionError(f"unhandled manuscript trace row {trace_id}")


def check_seed_contract() -> None:
    production = read_json("results/integrated/SEED_SENSITIVITY.json")
    independent = read_json("results/integrated/INDEPENDENT_SEED_SENSITIVITY.json")
    params = read_json("configs/integrated_PARAMETERS.json")["parameters"]
    registered_seeds = params["evidence.seeds"]["value"]
    margin = params["evidence.maximum_seed_delta"]["value"]
    minimum_negative_seeds = params["evidence.minimum_negative_seeds"]["value"]
    runs = production["seeds"]
    assert [run["seed"] for run in runs] == registered_seeds
    for run in runs:
        assert run["physical_unit_overlap_count"] == 0
        actions = run["reachable_actions"]
        assert len(actions) == 3 and set(actions) == {"CONTINUE", "INTERVENE", "REFUSE"}
        effects = {row["domain"]: row for row in run["effects"]}
        assert effects.keys() == TABLE_8.keys() and len(run["effects"]) == len(TABLE_8)
        assert all(row["physical_units"] == TABLE_8[domain][0] for domain, row in effects.items())

    for key in ("all_core_domains_noninferior", "at_least_one_core_domain_superior",
                "composite_successor_positive", "all_role_splits_isolated"):
        assert production[key] is independent[key] is True
    assert independent["registered_seed_sequence_agrees"] is True
    assert independent["all_seed_role_and_row_gates_closed"] is True
    assert independent["status"] == "VERIFIED_WITHIN_SCOPE"

    production_gates = {row["domain"]: row for row in production["prospective_robustness"]}
    independent_gates = {row["domain"]: row for row in independent["prospective_robustness"]}
    effects = {row["domain"]: row for row in production["repeated_seed_effects"]}
    assert production_gates.keys() == independent_gates.keys() == effects.keys() == TABLE_8.keys()
    assert all(len(summary) == len(TABLE_8) for summary in (
        production["prospective_robustness"], independent["prospective_robustness"], production["repeated_seed_effects"]
    ))
    for domain, gate in production_gates.items():
        assert {key: value for key, value in gate.items() if key != "seed_point_estimates"} == independent_gates[domain]
        points = [next(row["protected_enhanced_minus_anchor"] for row in run["effects"] if row["domain"] == domain)
                  for run in runs]
        assert gate["seed_point_estimates"] == points
        lower, upper = effects[domain]["unit_cluster_bootstrap_interval"]
        assert lower <= upper < margin and all(point <= margin for point in points)
        assert gate["superiority_pass"] is (upper < 0 and sum(point < 0 for point in points) >= minimum_negative_seeds)
        close(effects[domain]["mean_protected_enhanced_minus_anchor"], math.fsum(points) / len(points), 1e-12)


def check_grouped_coverage() -> None:
    coverage = read_json("results/rh20t_case_v1/grouped_coverage.json")
    assert coverage["condition"] == "nominal"
    for key, covered, total, expected in (
        ("blocks", 103, 106, "0.9717"),
        ("tasks", 29, 32, "0.9063"),
    ):
        assert coverage[key] == {"covered": covered, "total": total}
        proportion = (Decimal(covered) / total).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        assert proportion == Decimal(expected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check selected manuscript numbers and released aggregates.")
    parser.add_argument("--seed-sensitivity-only", action="store_true")
    args = parser.parse_args()
    if args.seed_sensitivity_only:
        for trace_id in ("N017", "N018", "N019", "N020", "N021"):
            check_claim(trace_id)
        check_seed_contract()
        print("PASS: Table 8 seed-sensitivity aggregate contract")
        return
    with TRACE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 21, f"expected 21 trace rows, found {len(rows)}"
    assert {row["trace_id"] for row in rows} == {f"N{index:03}" for index in range(1, 22)}
    for row in rows:
        for field in ("authoritative_source", "independent_evidence"):
            for relative in row[field].split(";"):
                path = ROOT / relative
                assert path.is_file(), f"missing {field} for {row['trace_id']}: {relative}"
        check_claim(row["trace_id"])
    check_grouped_coverage()
    check_seed_contract()
    print(f"PASS: {len(rows)} selected assertions (N001–N021, including two UConn diagnostics)")
    print("PASS: RH20T grouped coverage (97.17% blocks, 90.63% tasks)")
    print("PASS: Table 8 seed-sensitivity aggregate contract")


if __name__ == "__main__":
    main()
