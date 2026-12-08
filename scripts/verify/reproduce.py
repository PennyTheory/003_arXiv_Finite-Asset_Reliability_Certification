from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from farc_r5.controlled import write_factorial_result
from farc_r5.controlled_observability import write_controlled_observability_result
from farc_r5.decision import write_controlled_cost_result
from farc_r5.method_comparison import write_method_comparison
from farc_r5.paths import repository_root
from farc_r5.theory_experiment import write_theory_results


VERIFY_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(VERIFY_DIRECTORY))
from successor_generate import write_successor_verification


def require_empty_directory(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"output directory must be absent or empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate controlled paper results.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    require_empty_directory(output)
    completed = {
        "controlled_factorial": write_factorial_result(output / "controlled_factorial"),
        "controlled_cost": write_controlled_cost_result(output / "controlled_cost"),
        "controlled_observability": write_controlled_observability_result(output / "controlled_observability"),
        "theory": write_theory_results(output / "theory"),
        "method_comparison": write_method_comparison(output / "method_comparison"),
        "successor_gate_verification": write_successor_verification(output / "successor_gate_verification"),
    }
    controlled_scripts = repository_root() / "scripts" / "controlled"
    for name, script in (("controlled_extensions", "run_extensions.py"), ("holm_v2", "run_holm_v2.py")):
        result = output / name
        subprocess.run([sys.executable, str(controlled_scripts / script), "--output", str(result)], check=True)
        completed[name] = json.loads((result / "manifest.json").read_text())
    print(json.dumps({"status": "COMPLETED", "components": list(completed)}, indent=2))


if __name__ == "__main__":
    main()
