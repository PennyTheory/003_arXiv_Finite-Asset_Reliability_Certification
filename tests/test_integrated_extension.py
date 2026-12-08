from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd
import pytest


ROOT = repository_root() / "scripts" / "extension"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def processing():
    return load_module("successor_processing", ROOT / "processing" / "build_features.py")


@pytest.fixture(scope="module")
def model():
    return load_module("successor_model", ROOT / "model" / "develop_models.py")


@pytest.fixture(scope="module")
def independent():
    return load_module("successor_independent", ROOT / "independent" / "recompute_results.py")


def diagnostic_registry(tmp_path: Path) -> Path:
    source = json.loads((repository_root() / "configs" / "integrated_PARAMETERS.json").read_text(encoding="utf-8"))
    values = {
        "processing.smoke_seed": 19,
        "model.training_draws": 1,
        "model.parameter_draws": 2,
        "model.input_draws": 1,
        "model.aux_training_draws": 1,
        "model.aux_parameter_draws": 1,
        "model.aux_input_draws": 1,
        "model.outer_folds": 2,
        "model.inner_folds": 2,
        "model.inner_min_epochs": 4,
        "model.epochs": 8,
        "model.model_selection_bootstrap_samples": 10,
        "model.protection_bootstrap_samples": 25,
        "model.seed": 19,
        "model.device": "cpu",
        "heterogeneity.samples": 500,
        "heterogeneity.seed": 19,
        "independent.bootstrap_samples": 200,
        "independent.seed": 19,
        "evidence.seeds": [19, 20, 21, 22],
    }
    for name, value in values.items():
        source["parameters"][name]["value"] = value
    path = tmp_path / "PARAMETERS.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    return path


def smoke_run(tmp_path: Path, processing, model):
    registry = diagnostic_registry(tmp_path)
    processing_root = tmp_path / "processing"
    model_root = tmp_path / "model"
    processing.build(
        argparse.Namespace(
            battery_package=None,
            paderborn_processing="unused",
            milling_file="unused",
            nasa_mill=None,
            xjtu_package=None,
            phm2010_root=None,
            output_dir=str(processing_root),
            smoke=True,
            parameters=str(registry),
        )
    )
    report = model.run(
        argparse.Namespace(input_dir=str(processing_root), output_dir=str(model_root), parameters=str(registry))
    )
    return registry, processing_root, model_root, report


def test_registry_contains_only_successor_candidate_contract(model):
    parameters = model.DEFAULT_MODEL_PARAMETERS
    assert parameters["model.battery_candidate_models"] == ["gated_fusion"]
    assert parameters["model.bearing_candidate_models"] == ["enhancement", "concatenation"]
    assert parameters["model.milling_candidate_models"] == ["concatenation"]
    assert "model.protected_models" not in model.DEFAULT_REGISTRY.entries
    assert "model.stacking_grid_step" not in model.DEFAULT_REGISTRY.entries


def test_processing_emits_pre_outcome_quality_fields(processing):
    frame = processing.synthetic_frames()["bearing"]
    required = {
        "quality_anchor",
        "quality_enhancement",
        "synchronization_quality",
        "modality_reliability_anchor",
        "modality_reliability_enhancement",
        "quality_status",
    }
    assert required.issubset(frame.columns)
    assert set(frame["quality_status"]) == {"MEASURED_PRE_OUTCOME"}
    assert frame["quality_anchor"].between(0.0, 1.0).all()
    assert not any(token in str(name).lower() for name in frame.columns for token in ("future", "wear", "terminal"))


def test_feature_contract_rejects_outcome_like_predictor(processing):
    frame = processing.synthetic_frames()["bearing"].rename(columns={"anchor__signal": "anchor__future_failure"})
    with pytest.raises(ValueError, match="outcome-like"):
        processing.validate_domain_frame(frame, "bearing")


def test_grouped_folds_use_physical_units_and_class_capacity(model, processing):
    frame = processing.synthetic_frames()["battery"]
    y = frame["outcome"].to_numpy(int)
    groups = frame["unit_id"].to_numpy()
    seen = np.zeros(len(frame), dtype=int)
    for train, test in model.grouped_folds(y, groups, 3, 11):
        assert not (set(groups[train]) & set(groups[test]))
        seen[test] += 1
    assert np.array_equal(seen, np.ones(len(frame), dtype=int))


def test_two_layer_split_is_disjoint_and_class_aware(model, processing):
    frame = processing.synthetic_frames()["bearing"]
    development, calibration, trace = model.split_development_calibration(
        frame,
        model.DEFAULT_MODEL_PARAMETERS["model.outer_training_calibration_fraction"],
        31,
        model.DEFAULT_MODEL_PARAMETERS,
    )
    assert not (set(development.unit_id) & set(calibration.unit_id))
    assert development.outcome.nunique() == calibration.outcome.nunique() == 2
    assert trace["development_unit_count"] >= model.DEFAULT_MODEL_PARAMETERS["model.minimum_development_units"]


def test_small_domain_calibration_support_fails_closed_without_fake_units(model):
    frame = pd.DataFrame(
        {
            "unit_id": [f"tool:{index}" for index in range(8)],
            "outcome": [1] + [0] * 7,
        }
    )
    development, calibration, trace = model.split_development_calibration(
        frame,
        model.DEFAULT_MODEL_PARAMETERS["model.outer_training_calibration_fraction"],
        37,
        model.DEFAULT_MODEL_PARAMETERS,
    )
    assert not (set(development.unit_id) & set(calibration.unit_id))
    assert development.outcome.nunique() == 2
    assert calibration.outcome.nunique() == 1
    assert trace["calibration_class_status"] == "CALIBRATION_CLASS_SUPPORT_UNRESOLVED"
    assert trace["protection_admission_eligible"] is False


def test_auxiliary_binary_ineligibility_is_explicit_and_non_rescuing(model):
    single_class = pd.DataFrame({"unit_id": [f"u{i}" for i in range(15)], "outcome": [1] * 15})
    one_minor = pd.DataFrame({"unit_id": [f"u{i}" for i in range(16)], "outcome": [0] + [1] * 15})
    single = model.assess_auxiliary_binary_eligibility(
        single_class, model.DEFAULT_MODEL_PARAMETERS, "bearing_xjtu_trajectory"
    )
    minor = model.assess_auxiliary_binary_eligibility(
        one_minor, model.DEFAULT_MODEL_PARAMETERS, "milling_acoustic_vibration"
    )
    assert single["eligibility"] == minor["eligibility"] == "INELIGIBLE_FOR_BINARY_PROTECTION"
    assert single["reason"] == "SINGLE_CLASS_SUPPORT"
    assert minor["reason"] == "INSUFFICIENT_MINOR_CLASS_UNITS"
    assert single["core_gate_authority"] is minor["core_gate_authority"] is False


def test_domain_candidate_sets_are_not_silently_shared(model):
    p = model.DEFAULT_MODEL_PARAMETERS
    assert model.domain_candidate_models("battery", p) != model.domain_candidate_models("bearing", p)
    assert model.domain_candidate_models("milling", p) == ("concatenation",)


def test_one_candidate_protection_matches_independent_hand_recomputation(model):
    rows = []
    differences = [-0.10, -0.05, 0.00, 0.02]
    for index, difference in enumerate(differences):
        rows.extend(
            [
                {"domain": "bearing", "unit_id": f"u{index}", "record_id": f"r{index}", "outcome": 0, "policy": "anchor", "model": "anchor", "realized_loss": 0.20},
                {"domain": "bearing", "unit_id": f"u{index}", "record_id": f"r{index}", "outcome": 0, "policy": "protected_candidate", "model": "enhancement", "realized_loss": 0.20 + difference},
            ]
        )
    parameters = dict(model.DEFAULT_MODEL_PARAMETERS)
    parameters["model.protection_bootstrap_samples"] = 101
    parameters["evidence.maximum_seed_delta"] = 0.02
    observed = model.protect_one_candidate(pd.DataFrame(rows), "enhancement", parameters, 17)
    rng = np.random.default_rng(model.stable_seed(17, "protection-calibration"))
    boot = np.asarray(differences)[rng.integers(0, 4, size=(101, 4))].mean(axis=1)
    expected_upper = float(np.quantile(boot, 0.95, method="higher"))
    assert np.isclose(observed["upper_loss_difference"], expected_upper)
    assert observed["admitted"] is True
    assert observed["resampling_unit"] == "physical_unit"


def test_action_reachability_and_safe_set_boundary(model):
    loss = {"unsafe_continue": 1.0, "unnecessary_intervention": 0.20, "refusal": 0.15}
    actions = [
        model.action_from_pmf_draws(np.array([p]), np.array([1.0]), loss, 0.15, 0.10)["action"]
        for p in (0.0, 0.20, 1.0)
    ]
    assert actions == ["CONTINUE", "REFUSE", "INTERVENE"]
    assert set(model.validate_policy_reachability({"loss": loss, "risk_budget": 0.15, "damage_alpha": 0.10, "reachability_grid_points": 1001})) == {"CONTINUE", "INTERVENE", "REFUSE"}


def test_quality_failure_is_explicit_and_not_hidden(model, processing):
    frame = processing.synthetic_frames()["milling"].drop(columns=["quality_status"])
    quality, status = model.quality_reliability(frame)
    assert status == "QUALITY_UNRESOLVED"
    assert np.all(quality == 0.0)


def test_smoke_real_model_emits_d_c_e_trace_and_single_protection_candidate(tmp_path, processing, model):
    registry, _, model_root, report = smoke_run(tmp_path, processing, model)
    assert report["status"] == "VERIFIED_WITHIN_SCOPE"
    for domain, trace in report["actual_role_trace"].items():
        for fold in trace["outer_folds"]:
            assert not (set(fold["model_development_units"]) & set(fold["protection_calibration_units"]))
            assert not (set(fold["model_development_units"]) & set(fold["evaluation_units"]))
            assert not (set(fold["protection_calibration_units"]) & set(fold["evaluation_units"]))
            assert fold["candidate_count_at_protection"] == 1
            assert fold["outer_outcome_hidden_until_action"] is True
    rows = pd.read_csv(model_root / "policy_rows.csv")
    assert {"anchor", "protected_enhanced", "enhancement_ablation"}.issubset(set(rows.policy))
    assert not rows.duplicated(["domain", "unit_id", "record_id", "policy"]).any()


def test_independent_recomputation_agrees_with_raw_smoke_outputs(tmp_path, processing, model, independent):
    registry, _, model_root, _ = smoke_run(tmp_path, processing, model)
    result = independent.recompute(
        pd.read_csv(model_root / "posterior_draws.csv"),
        pd.read_csv(model_root / "policy_rows.csv"),
        json.loads((model_root / "FROZEN_MODEL_CONFIG.json").read_text()),
        registry,
    )
    assert result["status"] == "VERIFIED_WITHIN_SCOPE"
    assert result["actions_and_retention_agree"] is True
    assert result["maximum_numeric_error"] <= 1e-12


def test_independent_recomputation_detects_draw_corruption(tmp_path, processing, model, independent):
    registry, _, model_root, _ = smoke_run(tmp_path, processing, model)
    draws = pd.read_csv(model_root / "posterior_draws.csv")
    production = pd.read_csv(model_root / "policy_rows.csv")
    production.loc[0, "action"] = "REFUSE" if production.loc[0, "action"] != "REFUSE" else "CONTINUE"
    result = independent.recompute(
        draws,
        production,
        json.loads((model_root / "FROZEN_MODEL_CONFIG.json").read_text()),
        registry,
    )
    assert result["status"] == "REFUTED"
    assert result["actions_and_retention_agree"] is False


def test_formal_entry_retries_after_processing_failure(tmp_path, monkeypatch):
    formal = load_module("successor_formal_injection", ROOT / "formal" / "formal_evaluate.py")
    registry = diagnostic_registry(tmp_path)
    args = argparse.Namespace(
        battery_package=None,
        paderborn_processing="unused",
        milling_file="unused",
        nasa_mill=None,
        xjtu_package=None,
        phm2010_root=None,
        processing_output=str(tmp_path / "processing"),
        model_output=str(tmp_path / "model"),
        output_dir=str(tmp_path / "formal"),
        parameters=str(registry),
        smoke=True,
    )
    load_formal_module = formal.load_module

    def load_failing_model(name, path):
        module = load_formal_module(name, path)
        if path == formal.MODEL_CODE:
            def fail(_args):
                raise RuntimeError("injected failure")

            monkeypatch.setattr(module, "run", fail)
        return module

    with monkeypatch.context() as patch:
        patch.setattr(formal, "load_module", load_failing_model)
        with pytest.raises(RuntimeError, match="injected failure"):
            formal.run(args)
    assert (tmp_path / "processing" / "PROCESSING_MANIFEST.json").is_file()
    assert not (tmp_path / "formal" / "FORMAL_RESULT.json").exists()
    assert formal.run(args)["status"] == "COMPLETED"


def test_formal_entry_smoke_completes_with_new_contract(tmp_path):
    formal = load_module("successor_formal_smoke", ROOT / "formal" / "formal_evaluate.py")
    registry = diagnostic_registry(tmp_path)
    args = argparse.Namespace(
        battery_package=None,
        paderborn_processing="unused",
        milling_file="unused",
        nasa_mill=None,
        xjtu_package=None,
        phm2010_root=None,
        processing_output=str(tmp_path / "processing"),
        model_output=str(tmp_path / "model"),
        output_dir=str(tmp_path / "formal"),
        parameters=str(registry),
        smoke=True,
    )
    result = formal.run(args)
    assert result["status"] == "COMPLETED"
    assert result["track"] == "DIAGNOSTIC_SMOKE"
