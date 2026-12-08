from __future__ import annotations

import argparse
import json
from pathlib import Path

from farc_r5.controlled_observability import write_controlled_observability_result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(
        json.dumps(
            write_controlled_observability_result(arguments.output),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
