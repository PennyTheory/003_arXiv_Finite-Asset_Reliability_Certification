from __future__ import annotations

import argparse
import json
from pathlib import Path

from farc_r5.rh20t_analysis import write_rh20t_result
from farc_r5.rh20t_planning import write_rh20t_diagnostic


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--roles-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = write_rh20t_result(
        arguments.cache,
        arguments.roles,
        arguments.roles_manifest,
        arguments.output,
    )
    diagnostic = write_rh20t_diagnostic(arguments.output)
    print(json.dumps({"result": result, "diagnostic": diagnostic}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
