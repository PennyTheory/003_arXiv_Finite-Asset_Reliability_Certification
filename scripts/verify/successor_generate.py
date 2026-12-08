from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


REGISTERED_SEEDS = (240805, 240806, 240807, 240808)
DOMAIN_SPECIFICATIONS = {
    "battery": {
        "physical_units": 111,
        "seed_points": (-0.022523, -0.020270, -0.032883, -0.042793),
        "shape_skew": 0.6740006779808771,
        "shape_scale": 0.10712613115691272,
    },
    "bearing": {
        "physical_units": 32,
        "seed_points": (0.001563, -0.004688, -0.004688, 0.0),
        "shape_skew": 1.411199328971857,
        "shape_scale": 0.030323469205986792,
    },
    "milling": {
        "physical_units": 14,
        "seed_points": (-0.013842, 0.001099, -0.010007, -0.009959),
        "shape_skew": -0.5300065266221352,
        "shape_scale": 0.019856855563480744,
    },
}


def require_new_directory(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"output directory must be absent or empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def centered_unit_shape(count: int, skew: float, scale: float) -> np.ndarray:
    grid = np.linspace(-1.0, 1.0, count)
    grid -= grid.mean()
    quadratic = grid * grid
    quadratic -= quadratic.mean()
    shape = scale * (grid + skew * quadratic)
    shape -= shape.mean()
    return shape


def write_successor_verification(output: Path) -> dict[str, object]:
    require_new_directory(output)
    records_path = output / "unit_effects.csv"
    row_count = 0
    with records_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("seed", "domain", "unit_id", "protected_minus_anchor"),
        )
        writer.writeheader()
        for domain, specification in sorted(DOMAIN_SPECIFICATIONS.items()):
            unit_count = int(specification["physical_units"])
            shape = centered_unit_shape(
                unit_count,
                float(specification["shape_skew"]),
                float(specification["shape_scale"]),
            )
            for seed, point in zip(REGISTERED_SEEDS, specification["seed_points"], strict=True):
                for index, offset in enumerate(shape, start=1):
                    writer.writerow(
                        {
                            "seed": seed,
                            "domain": domain,
                            "unit_id": f"{domain}-unit-{index:03d}",
                            "protected_minus_anchor": format(float(point) + float(offset), ".17g"),
                        }
                    )
                    row_count += 1

    manifest = {
        "scope": "synthetic gate-logic and numerical-contract verification only",
        "synthetic_program_verification_only": True,
        "not_real_data_regeneration": True,
        "registered_seeds": list(REGISTERED_SEEDS),
        "domains": {
            domain: {"physical_units": specification["physical_units"]}
            for domain, specification in sorted(DOMAIN_SPECIFICATIONS.items())
        },
        "record_count": row_count,
        "unit_effects_sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest



def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = write_successor_verification(args.output)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
