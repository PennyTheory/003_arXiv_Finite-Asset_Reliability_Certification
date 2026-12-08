from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

from farc_r5.paths import repository_root

VERIFY_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(VERIFY_DIRECTORY))
from successor_verify import verify_successor


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(actual: float, expected: float, *, tolerance: float = 1e-12) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError(f"expected {expected!r}, observed {actual!r}")


def verify_controlled(root: Path, claims: dict) -> list[str]:
    checked = []
    manifest = load_json(root / "controlled_factorial" / "manifest.json")
    expected = claims["controlled_factorial"]
    assert manifest["cell_count"] == expected["cell_count"]
    assert manifest["active_executable_policy_cells"] == expected["active_cells"]
    assert manifest["paired_adjacent_comparisons"] == expected["paired_adjacent_comparisons"]
    assert manifest["monotonicity_violations"] == expected["operational_monotonicity_violations"]
    assert manifest["raw_monotonicity_violations"] == expected["raw_monotonicity_violations"]
    rows = load_csv(root / "controlled_factorial" / "cell_certificates.csv")
    retention = [float(row["operational_safe_retention"]) for row in rows if row["policy_active"] == "True"]
    close(min(retention), expected["retention_min"])
    close(max(retention), expected["retention_max"])
    checked.append("controlled_factorial")

    manifest = load_json(root / "controlled_cost" / "manifest.json")
    expected = claims["controlled_cost"]
    assert manifest["cost_benefit_authorized_cells"] == expected["cost_benefit_authorized_cells"]
    rows = [row for row in load_csv(root / "controlled_cost" / "cell_cost_certificates.csv") if row["cost_benefit_certified"] == "True"]
    assert len(rows) == expected["cost_benefit_authorized_cells"]
    for field, low_key, high_key in (("evaluation_retention", "evaluation_retention_min", "evaluation_retention_max"), ("evaluation_selective_risk", "selective_risk_min", "selective_risk_max"), ("regret_upper_hoeffding", "regret_upper_min", "regret_upper_max")):
        values = [float(row[field]) for row in rows]
        close(min(values), expected[low_key])
        close(max(values), expected[high_key])
    checked.append("controlled_cost")

    scenarios = {row["scenario"]: row for row in load_csv(root / "controlled_observability" / "scenario_certificates.csv")}
    expected = claims["controlled_observability"]
    low, high = scenarios["low_observability"], scenarios["high_observability"]
    for field, key in (("empirical_tv", "low_tv"), ("tv_upper", "low_tv_upper"), ("retention_ceiling", "low_retention_ceiling")):
        close(low[field], expected[key])
    assert (low["policy_active"] == "True") is expected["low_policy_active"]
    for field, key in (("empirical_tv", "high_tv"), ("P_risk_upper", "high_risk_upper_p"), ("Q_risk_upper", "high_risk_upper_q")):
        close(high[field], expected[key])
    assert (high["policy_active"] == "True") is expected["high_policy_active"]
    checked.append("controlled_observability")

    theory = load_json(root / "theory" / "manifest.json")
    expected = claims["theory"]
    close(theory["maximum_sharpness_slack"], expected["maximum_sharpness_slack"])
    close(theory["maximum_planning_validation_error"], expected["maximum_planning_validation_error"])
    assert theory["planning_validation_repetitions"] == expected["planning_repetitions"]
    checked.append("theory")

    expected = claims["method_comparison"]
    for row in load_csv(root / "method_comparison" / "selection_comparison.csv"):
        close(row["false_authorization_rate"], expected["selection_false_authorization"][row["method"]])
    for row in load_csv(root / "method_comparison" / "shift_comparison.csv"):
        close(row["false_authorization_rate"], expected["shift_false_authorization"][row["method"]])
    checked.append("method_comparison")
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify regenerated controlled results.")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--expected", type=Path, default=repository_root() / "configs" / "expected_outputs.json")
    args = parser.parse_args()
    claims = load_json(args.expected)
    checked = verify_controlled(args.results, claims)
    successor = verify_successor(args.results / "successor_gate_verification", claims["successor_gate_verification"])
    assert successor["status"] == "verified"
    checked.append("successor_gate_verification")
    for name, script, results_arg in (
        ("controlled_extensions", "recompute_v1_1.py", "--results"),
        ("holm_v2", "recompute_holm_v2.py", "--generated"),
    ):
        result_dir = args.results / name
        assert (result_dir / "manifest.json").is_file(), f"missing reproduced results: {result_dir}"
        subprocess.run(
            [sys.executable, str(VERIFY_DIRECTORY / script), results_arg, str(result_dir),
             "--output", str(args.results / f"independent_{name}")],
            check=True,
        )
        checked.append(name)
    print(json.dumps({"status": "PASS", "components": checked}, indent=2))


if __name__ == "__main__":
    main()
