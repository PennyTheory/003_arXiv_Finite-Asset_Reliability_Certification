#!/usr/bin/env python3
"""Restartable local-only entry point for the integrated exploratory workflow."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from farc_r5.paths import repository_root


HERE = Path(__file__).resolve().parent
EXTENSION_ROOT = repository_root() / "scripts" / "extension"
PROCESSING_CODE = EXTENSION_ROOT / "processing" / "build_features.py"
MODEL_CODE = EXTENSION_ROOT / "model" / "develop_models.py"
HETEROGENEITY_CODE = EXTENSION_ROOT / "model" / "heterogeneity.py"
PARAMETER_CODE = EXTENSION_ROOT / "parameters" / "load_parameters.py"
DEFAULT_PARAMETERS = repository_root() / "configs" / "integrated_PARAMETERS.json"
DEFAULT_PROCESSING_OUTPUT = repository_root() / "outputs" / "integrated" / "processing"
DEFAULT_MODEL_OUTPUT = repository_root() / "outputs" / "integrated" / "model"
DEFAULT_OUTPUT = repository_root() / "outputs" / "integrated"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight(args: argparse.Namespace) -> dict:
    required_code = [PROCESSING_CODE, MODEL_CODE, HETEROGENEITY_CODE, PARAMETER_CODE]
    missing_code = [str(path) for path in required_code if not path.is_file()]
    if missing_code:
        raise FileNotFoundError(f"missing program files: {missing_code}")
    parameter_path = Path(getattr(args, "parameters", DEFAULT_PARAMETERS)).resolve()
    if not parameter_path.is_file():
        raise FileNotFoundError(f"canonical parameter registry is absent: {parameter_path}")
    parameter_module = load_module("integrated_parameter_registry_preflight", PARAMETER_CODE)
    registry = parameter_module.load_registry(parameter_path)
    inputs = {"parameter_registry_sha256": registry.digest}
    if not args.smoke:
        if not args.battery_package:
            raise ValueError("--battery-package is required for the real-data entry")
        battery = Path(args.battery_package).resolve()
        expected = battery / "data" / "04_cycle_targets_features.csv"
        if not expected.is_file():
            raise FileNotFoundError(f"local battery reuse table is absent: {expected}")
        inputs["battery_cycle_table_sha256"] = sha256(expected)
        if not args.paderborn_processing or not args.milling_file:
            raise ValueError("--paderborn-processing and --milling-file are required for real-data evaluation")
        paderborn = Path(args.paderborn_processing).resolve()
        paderborn_files = [
            paderborn / "development.csv",
            paderborn / "policy_calibration_inputs.csv",
            paderborn / "sealed" / "policy_calibration_outcomes.csv",
        ]
        for path in paderborn_files:
            if not path.is_file():
                raise FileNotFoundError(f"local bearing input is absent: {path}")
            inputs[f"bearing_{path.name}_sha256"] = sha256(path)
        milling = Path(args.milling_file).resolve()
        if not milling.is_file():
            raise FileNotFoundError(f"local milling input is absent: {milling}")
        inputs["milling_table_sha256"] = sha256(milling)
        if args.nasa_mill:
            nasa = Path(args.nasa_mill).resolve()
            if not nasa.is_file():
                raise FileNotFoundError(f"local NASA Mill input is absent: {nasa}")
            inputs["nasa_mill_sha256"] = sha256(nasa)
        if getattr(args, "xjtu_package", None):
            xjtu = Path(args.xjtu_package).resolve()
            for name in ("minute_features.csv", "feature_contract.json", "package_manifest.json"):
                path = xjtu / name
                if not path.is_file():
                    raise FileNotFoundError(f"local XJTU-SY reuse-package input is absent: {path}")
                inputs[f"xjtu_{name}_sha256"] = sha256(path)
        if getattr(args, "phm2010_root", None):
            phm = Path(args.phm2010_root).resolve()
            for cutter in (1, 4, 6):
                wear = phm / f"c{cutter}" / f"c{cutter}_wear.csv"
                records = sorted((phm / f"c{cutter}" / f"c{cutter}").glob("c_*.csv"))
                if not wear.is_file() or len(records) != 315:
                    raise FileNotFoundError(f"local PHM2010 cutter c{cutter} inputs are incomplete")
                inputs[f"phm2010_c{cutter}_wear_sha256"] = sha256(wear)
    return {
        "code_hashes": {path.name: sha256(path) for path in required_code},
        "input_hashes": inputs,
    }


def run(args: argparse.Namespace) -> dict:
    checks = preflight(args)
    processing = load_module("integrated_processing", PROCESSING_CODE)
    model = load_module("integrated_model", MODEL_CODE)
    heterogeneity = load_module("integrated_heterogeneity", HETEROGENEITY_CODE)
    processing_output = Path(args.processing_output).resolve()
    model_output = Path(args.model_output).resolve()
    formal_output = Path(args.output_dir).resolve()
    processing_args = argparse.Namespace(
        battery_package=args.battery_package,
        paderborn_processing=args.paderborn_processing,
        milling_file=args.milling_file,
        nasa_mill=args.nasa_mill,
        xjtu_package=getattr(args, "xjtu_package", None),
        phm2010_root=getattr(args, "phm2010_root", None),
        output_dir=str(processing_output),
        smoke=args.smoke,
        parameters=str(getattr(args, "parameters", DEFAULT_PARAMETERS)),
    )
    processing_manifest = processing.build(processing_args)
    model_args = argparse.Namespace(
        input_dir=str(processing_output),
        output_dir=str(model_output),
        parameters=str(getattr(args, "parameters", DEFAULT_PARAMETERS)),
    )
    development = model.run(model_args)
    heterogeneity_result = heterogeneity.analyze(
        __import__("pandas").read_csv(model_output / "policy_rows.csv"),
        str(getattr(args, "parameters", DEFAULT_PARAMETERS)),
    )
    formal_output.mkdir(parents=True, exist_ok=True)
    (formal_output / "HETEROGENEITY_RESULT.json").write_text(
        json.dumps(heterogeneity_result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    result = {
        "run_id": "FARC-R5-COMPOSITE-SUCCESSOR-EXPLORATORY",
        "track": "DIAGNOSTIC_SMOKE" if args.smoke else "EXPLORATORY",
        "preflight": checks,
        "processing_status": processing_manifest["status"],
        "executed_auxiliary_roles": processing_manifest.get("executed_auxiliary_roles", {}),
        "model_status": development["status"],
        "heterogeneity_status": heterogeneity_result["status"],
        "actual_role_trace": development["actual_role_trace"],
        "domain_candidate_sets": development["config"]["domain_candidate_sets"],
        "protection_contract": development["config"]["protection_calibration"],
        "core_gate_contract": {
            "all_core_domains_noninferior": "repeated-seed upper interval < registered +0.02 margin",
            "at_least_one_core_domain_superior": "repeated-seed upper interval < 0 and minimum registered negative seeds",
            "auxiliary_rescue_allowed": False,
        },
        "status": "COMPLETED",
    }
    (formal_output / "FORMAL_RESULT.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--battery-package")
    parser.add_argument("--paderborn-processing")
    parser.add_argument("--milling-file")
    parser.add_argument("--nasa-mill")
    parser.add_argument("--xjtu-package")
    parser.add_argument("--phm2010-root")
    parser.add_argument("--processing-output", default=str(DEFAULT_PROCESSING_OUTPUT))
    parser.add_argument("--model-output", default=str(DEFAULT_MODEL_OUTPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--parameters", default=str(DEFAULT_PARAMETERS))
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    result = run(parse_args())
    print(json.dumps({"status": result["status"], "track": result["track"]}, sort_keys=True))


if __name__ == "__main__":
    main()
