from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from farc_r5.paths import repository_root

import pytest


ROOT = repository_root()
sys.path.insert(0, str(ROOT / "scripts" / "verify"))

from successor_generate import write_successor_verification
from successor_verify import verify_successor


def expected_claims() -> dict:
    return json.loads((ROOT / "configs/expected_outputs.json").read_text(encoding="utf-8"))[
        "successor_gate_verification"
    ]


def test_synthetic_unit_records_reproduce_registered_gate(tmp_path: Path) -> None:
    output = tmp_path / "successor"
    manifest = write_successor_verification(output)
    observed = verify_successor(output, expected_claims())
    assert manifest["synthetic_program_verification_only"] is True
    assert observed["status"] == "verified"
    assert observed["all_core_domains_noninferior"] is True
    assert observed["at_least_one_core_domain_superior"] is True
    assert observed["composite_successor_positive"] is True
    assert observed["gates"]["bearing"]["superior"] is False


def test_successor_verifier_rejects_changed_unit_effect(tmp_path: Path) -> None:
    output = tmp_path / "successor"
    write_successor_verification(output)
    path = output / "unit_effects.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["protected_minus_anchor"] = "1.0"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(AssertionError, match="hash disagrees"):
        verify_successor(output, expected_claims())


def test_successor_scope_cannot_be_presented_as_real_data_regeneration(tmp_path: Path) -> None:
    output = tmp_path / "successor"
    write_successor_verification(output)
    path = output / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["not_real_data_regeneration"] = False
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AssertionError, match="non-regeneration boundary"):
        verify_successor(output, expected_claims())
