"""Freeze outcome-blind HAIRLAB physical-cell roles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from farc_r5.hairlab_roles import write_roles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    print(
        json.dumps(
            write_roles(
                arguments.census,
                arguments.output_directory / "hairlab_roles.csv",
                arguments.output_directory / "hairlab_roles_manifest.json",
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
