from __future__ import annotations

import argparse
import json
from pathlib import Path

from farc_r5.hairlab_frontier import write_hairlab_frontier


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(
        json.dumps(
            write_hairlab_frontier(arguments.cycles, arguments.roles, arguments.output),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
