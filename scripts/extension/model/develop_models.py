#!/usr/bin/env python3
"""Grouped posterior-predictive comparison with gated multimodal fusion."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold, ShuffleSplit, StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn


HERE = Path(__file__).resolve().parent
EXTENSION_ROOT = repository_root() / "scripts" / "extension"
DEFAULT_INPUT = repository_root() / "outputs" / "integrated" / "processing"
DEFAULT_OUTPUT = repository_root() / "outputs" / "integrated" / "model"
PARAMETER_CODE = EXTENSION_ROOT / "parameters" / "load_parameters.py"


def load_parameter_module():
    spec = importlib.util.spec_from_file_location("integrated_parameter_registry_model", PARAMETER_CODE)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError(f"cannot load {PARAMETER_CODE}")
    sys.modules["integrated_parameter_registry_model"] = module
    spec.loader.exec_module(module)
    return module


PARAMETERS = load_parameter_module()
DEFAULT_PARAMETERS = PARAMETERS.DEFAULT_REGISTRY
DEFAULT_REGISTRY = PARAMETERS.load_registry(DEFAULT_PARAMETERS)
DEFAULT_MODEL_PARAMETERS = DEFAULT_REGISTRY.for_consumer("model")
MODEL_NAMES = tuple(DEFAULT_MODEL_PARAMETERS["model.names"])
AUXILIARY_MODEL_DOMAINS = tuple(DEFAULT_MODEL_PARAMETERS["model.auxiliary_domains"])
CORE_DOMAINS = tuple(DEFAULT_MODEL_PARAMETERS["model.core_domains"])
NUMERICAL_TOLERANCE = 1e-12


def domain_candidate_models(domain: str, parameters: dict) -> tuple[str, ...]:
    """Resolve the one active candidate set for a domain from the registry."""
    key = {
        "battery": "model.battery_candidate_models",
        "bearing": "model.bearing_candidate_models",
        "milling": "model.milling_candidate_models",
    }.get(domain)
    if key is None:
        return ("concatenation",)
    candidates = tuple(parameters[key])
    if not candidates or any(name not in MODEL_NAMES for name in candidates):
        raise ValueError(f"{domain}: registered candidate set is invalid")
    return candidates


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def model_domains_from_manifest(
    input_root: Path,
    parameters: dict | None = None,
) -> tuple[list[str], dict]:
    if parameters is None:
        parameters = DEFAULT_MODEL_PARAMETERS
    core_domains = tuple(parameters["model.core_domains"])
    auxiliary_domains = tuple(parameters["model.auxiliary_domains"])
    manifest_path = input_root / "PROCESSING_MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"processing manifest is absent: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    declared = manifest.get("domains", {})
    missing = [domain for domain in core_domains if domain not in declared]
    if missing:
        raise ValueError(f"processing manifest lacks required core domains: {missing}")
    domains = list(core_domains) + [domain for domain in auxiliary_domains if domain in declared]
    for domain in domains:
        path = input_root / f"{domain}_features.csv"
        expected_hash = declared[domain].get("output_sha256")
        if not path.is_file() or not expected_hash or sha256(path) != expected_hash:
            raise ValueError(f"{domain}: feature table is absent or differs from the current processing manifest")
    return domains, manifest


def equal_unit_class_weights(groups: np.ndarray, y: np.ndarray) -> np.ndarray:
    groups = np.asarray(groups)
    y = np.asarray(y, dtype=int)
    weights = np.zeros(len(groups), dtype=float)
    for group in np.unique(groups):
        mask = groups == group
        weights[mask] = 1.0 / mask.sum()
    for label in (0, 1):
        mask = y == label
        total = weights[mask].sum()
        if total <= 0:
            raise ValueError("training partition lacks a class")
        weights[mask] *= 0.5 / total
    return weights / weights.mean()


def grouped_folds(y: np.ndarray, groups: np.ndarray, splits: int, seed: int):
    unique_groups = np.unique(groups)
    unit_labels = pd.DataFrame({"group": groups, "outcome": y}).groupby("group", sort=False)["outcome"].max()
    class_capacity = int(unit_labels.value_counts().min()) if not unit_labels.empty else 0
    if unit_labels.nunique() == 2 and class_capacity >= 2:
        n_splits = min(splits, len(unique_groups), class_capacity)
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        candidate_folds = splitter.split(np.zeros(len(y)), y, groups)
    else:
        # Some domains (notably milling) have both record classes inside every
        # physical tool, so max(outcome) is not a valid unit stratum. GroupKFold
        # preserves tool isolation without inventing a tool-level label.
        n_splits = min(splits, len(unique_groups))
        if n_splits < 2:
            raise ValueError("at least two physical units are required")
        candidate_folds = GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups)
    for train, test in candidate_folds:
        if np.unique(y[train]).size != 2:
            raise ValueError("grouped training fold lacks row-level class support")
        yield train, test


def bootstrap_units(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    attempts: int | None = None,
) -> pd.DataFrame:
    if attempts is None:
        attempts = DEFAULT_MODEL_PARAMETERS["model.bootstrap_attempts"]
    units = np.asarray(sorted(frame["unit_id"].unique()))
    for _ in range(attempts):
        sampled = rng.choice(units, size=len(units), replace=True)
        parts = []
        for occurrence, unit in enumerate(sampled):
            part = frame.loc[frame["unit_id"].eq(unit)].copy()
            part["_bootstrap_unit"] = f"{unit}::b{occurrence:04d}"
            parts.append(part)
        output = pd.concat(parts, ignore_index=True)
        if output["outcome"].nunique() == 2:
            return output
    raise RuntimeError("unit bootstrap could not retain both classes")


class BayesianLogistic:
    """MAP logistic model with a Laplace parameter approximation."""

    def __init__(self, c_value: float, max_iter: int):
        self.c_value = c_value
        self.max_iter = max_iter
        self.scaler = StandardScaler()
        self.mean: np.ndarray | None = None
        self.covariance: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> "BayesianLogistic":
        z = self.scaler.fit_transform(x)
        model = LogisticRegression(C=self.c_value, solver="lbfgs", max_iter=self.max_iter)
        model.fit(z, y, sample_weight=weights)
        design = np.column_stack([np.ones(len(z)), z])
        mean = np.concatenate([model.intercept_, model.coef_.ravel()])
        probability = 1.0 / (1.0 + np.exp(-np.clip(design @ mean, -40.0, 40.0)))
        curvature = weights * probability * (1.0 - probability)
        precision = design.T @ (design * curvature[:, None])
        precision += np.diag(np.concatenate([[1e-6], np.full(z.shape[1], 1.0 / self.c_value)]))
        covariance = np.linalg.pinv(precision, hermitian=True)
        eigenvalue, eigenvector = np.linalg.eigh((covariance + covariance.T) / 2.0)
        self.mean = mean
        self.covariance = (eigenvector * np.clip(eigenvalue, 1e-12, None)) @ eigenvector.T
        return self

    def predict_draws(self, x: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
        if self.mean is None or self.covariance is None:
            raise RuntimeError("model is not fitted")
        z = self.scaler.transform(x)
        design = np.column_stack([np.ones(len(z)), z])
        parameters = rng.multivariate_normal(self.mean, self.covariance, size=draws)
        logits = design @ parameters.T
        return 1.0 / (1.0 + np.exp(-np.clip(logits.T, -40.0, 40.0)))

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None:
            raise RuntimeError("model is not fitted")
        z = self.scaler.transform(x)
        logits = np.column_stack([np.ones(len(z)), z]) @ self.mean
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


class GatedFusionNet(nn.Module):
    def __init__(self, anchor_size: int, enhancement_size: int, hidden: int, dropout: float):
        super().__init__()
        self.anchor = nn.Sequential(nn.Linear(anchor_size, hidden), nn.Tanh())
        self.enhancement = nn.Sequential(nn.Linear(enhancement_size, hidden), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(anchor_size + enhancement_size, hidden), nn.Sigmoid())
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden, 1)

    def forward(self, anchor: torch.Tensor, enhancement: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        anchor_latent = self.anchor(anchor)
        enhancement_latent = self.enhancement(enhancement)
        gate = self.gate(torch.cat([anchor, enhancement], dim=1))
        fused = anchor_latent + gate * enhancement_latent
        return self.output(self.dropout(fused)).squeeze(1), gate


class GatedFusionEstimator:
    """Learned cross-modal gate; dropout draws approximate parameter uncertainty."""

    def __init__(self, epochs: int, seed: int, device: str, parameters: dict | None = None):
        if parameters is None:
            parameters = DEFAULT_MODEL_PARAMETERS
        self.epochs = epochs
        self.seed = seed
        self.device = torch.device(device)
        self.parameters = parameters
        self.anchor_scaler = StandardScaler()
        self.enhancement_scaler = StandardScaler()
        self.network: GatedFusionNet | None = None

    def fit(
        self,
        anchor: np.ndarray,
        enhancement: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
    ) -> "GatedFusionEstimator":
        torch.manual_seed(self.seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        anchor_z = self.anchor_scaler.fit_transform(anchor).astype("float32")
        enhancement_z = self.enhancement_scaler.fit_transform(enhancement).astype("float32")
        self.network = GatedFusionNet(
            anchor.shape[1],
            enhancement.shape[1],
            hidden=self.parameters["model.gate_hidden_units"],
            dropout=self.parameters["model.gate_dropout"],
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.parameters["model.gate_learning_rate"],
            weight_decay=self.parameters["model.gate_weight_decay"],
        )
        xa = torch.as_tensor(anchor_z, device=self.device)
        xe = torch.as_tensor(enhancement_z, device=self.device)
        target = torch.as_tensor(y.astype("float32"), device=self.device)
        sample_weight = torch.as_tensor(weights.astype("float32"), device=self.device)
        best_state = None
        best_loss = math.inf
        stale = 0
        for _ in range(self.epochs):
            self.network.train()
            optimizer.zero_grad(set_to_none=True)
            logits, _ = self.network(xa, xe)
            loss = (nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none") * sample_weight).mean()
            loss.backward()
            optimizer.step()
            current = float(loss.detach().cpu())
            if current < best_loss - self.parameters["model.gate_min_delta"]:
                best_loss = current
                best_state = {name: value.detach().cpu().clone() for name, value in self.network.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= self.parameters["model.gate_patience"]:
                break
        if best_state is None:
            raise RuntimeError("gated fusion failed to fit")
        self.network.load_state_dict(best_state)
        return self

    def predict_draws(
        self,
        anchor: np.ndarray,
        enhancement: np.ndarray,
        draws: int,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.network is None:
            raise RuntimeError("model is not fitted")
        xa = torch.as_tensor(self.anchor_scaler.transform(anchor).astype("float32"), device=self.device)
        xe = torch.as_tensor(self.enhancement_scaler.transform(enhancement).astype("float32"), device=self.device)
        probabilities = []
        gates = []
        self.network.train()
        with torch.no_grad():
            for draw in range(draws):
                torch.manual_seed(seed + draw)
                logits, gate = self.network(xa, xe)
                probabilities.append(torch.sigmoid(logits).cpu().numpy())
                gates.append(gate.mean(dim=1).cpu().numpy())
        return np.asarray(probabilities), np.asarray(gates)

    def predict(self, anchor: np.ndarray, enhancement: np.ndarray) -> np.ndarray:
        if self.network is None:
            raise RuntimeError("model is not fitted")
        self.network.eval()
        xa = torch.as_tensor(self.anchor_scaler.transform(anchor).astype("float32"), device=self.device)
        xe = torch.as_tensor(self.enhancement_scaler.transform(enhancement).astype("float32"), device=self.device)
        with torch.no_grad():
            logits, _ = self.network(xa, xe)
        return torch.sigmoid(logits).cpu().numpy()


@dataclass(frozen=True)
class FeatureBlocks:
    anchor: list[str]
    enhancement: list[str]

    def for_model(self, name: str) -> list[str]:
        if name == "anchor":
            return self.anchor
        if name == "enhancement":
            return self.enhancement
        if name == "concatenation":
            return self.anchor + self.enhancement
        raise ValueError(name)


def fit_map_model(
    name: str,
    frame: pd.DataFrame,
    blocks: FeatureBlocks,
    epochs: int,
    seed: int,
    device: str,
    parameters: dict | None = None,
):
    if parameters is None:
        parameters = DEFAULT_MODEL_PARAMETERS
    y = frame["outcome"].to_numpy(dtype=int)
    group_column = "_bootstrap_unit" if "_bootstrap_unit" in frame else "unit_id"
    weights = equal_unit_class_weights(frame[group_column].to_numpy(), y)
    if name == "gated_fusion":
        return GatedFusionEstimator(epochs=epochs, seed=seed, device=device, parameters=parameters).fit(
            frame[blocks.anchor].to_numpy(float), frame[blocks.enhancement].to_numpy(float), y, weights
        )
    features = blocks.for_model(name)
    return BayesianLogistic(
        c_value=parameters["model.logistic_c"],
        max_iter=parameters["model.logistic_max_iter"],
    ).fit(frame[features].to_numpy(float), y, weights)


def map_predict(name: str, model, frame: pd.DataFrame, blocks: FeatureBlocks) -> np.ndarray:
    if name == "gated_fusion":
        return model.predict(frame[blocks.anchor].to_numpy(float), frame[blocks.enhancement].to_numpy(float))
    return model.predict(frame[blocks.for_model(name)].to_numpy(float))


def unit_log_loss_values(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-9, 1.0 - 1e-9)
    outcomes = np.asarray(outcomes, dtype=int)
    groups = np.asarray(groups)
    if probabilities.shape != outcomes.shape or probabilities.shape != groups.shape:
        raise ValueError("candidate log-loss inputs must be aligned")
    row_loss = -(outcomes * np.log(probabilities) + (1 - outcomes) * np.log1p(-probabilities))
    part = pd.DataFrame({"unit_id": groups, "loss": row_loss}).groupby("unit_id", sort=True)["loss"].mean()
    return part.index.to_numpy(), part.to_numpy(dtype=float)


def split_development_calibration(
    frame: pd.DataFrame,
    fraction: float,
    seed: int,
    parameters: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split outer-training units, never records, into D and C roles."""
    units = pd.DataFrame(
        frame.groupby("unit_id", sort=True)["outcome"].max().rename("unit_outcome")
    ).reset_index()
    minimum_d = int(parameters["model.minimum_development_units"])
    minimum_c = int(parameters["model.minimum_calibration_units"])
    if len(units) < minimum_d + minimum_c or frame["outcome"].nunique() != 2:
        raise ValueError("outer-training units cannot support a two-class D/C split")
    n_calibration = max(minimum_c, int(math.ceil(len(units) * fraction)))
    n_calibration = min(n_calibration, len(units) - minimum_d)
    for attempt in range(20):
        if units["unit_outcome"].nunique() == 2:
            splitter = StratifiedShuffleSplit(
                n_splits=1,
                test_size=n_calibration,
                random_state=stable_seed(seed, "development-calibration", attempt),
            )
        else:
            splitter = ShuffleSplit(
                n_splits=1,
                test_size=n_calibration,
                random_state=stable_seed(seed, "development-calibration", attempt),
            )
        try:
            if units["unit_outcome"].nunique() == 2:
                development_index, calibration_index = next(
                    splitter.split(units[["unit_id"]], units["unit_outcome"])
                )
            else:
                development_index, calibration_index = next(splitter.split(units[["unit_id"]]))
        except ValueError:
            continue
        development_units = set(units.iloc[development_index]["unit_id"])
        calibration_units = set(units.iloc[calibration_index]["unit_id"])
        development = frame.loc[frame["unit_id"].isin(development_units)].copy().reset_index(drop=True)
        calibration = frame.loc[frame["unit_id"].isin(calibration_units)].copy().reset_index(drop=True)
        if development["outcome"].nunique() == 2 and calibration["outcome"].nunique() == 2:
            return development, calibration, {
                "development_units": sorted(development_units),
                "calibration_units": sorted(calibration_units),
                "fraction_requested": fraction,
                "calibration_unit_count": len(calibration_units),
                "development_unit_count": len(development_units),
                "split_seed": stable_seed(seed, "development-calibration", attempt),
                "calibration_class_status": "TWO_CLASS_SUPPORT",
                "protection_admission_eligible": True,
            }

    # Preserve a two-class development set and use calibration only as a
    # diagnostic role when the small physical-unit sample cannot support both
    # classes in all three D/C/E roles.  Such a calibration set can never admit
    # enhancement; the caller must fail closed to anchor.
    rng = np.random.default_rng(stable_seed(seed, "development-calibration-single-class"))
    available_by_class: dict[int, list[object]] = {}
    for label, part in units.groupby("unit_outcome", sort=True):
        unit_ids = part["unit_id"].to_numpy(copy=True)
        rng.shuffle(unit_ids)
        available_by_class[int(label)] = unit_ids[1:].tolist()
    calibration_units_list: list[object] = []
    for label in sorted(available_by_class, key=lambda value: len(available_by_class[value]), reverse=True):
        remaining = n_calibration - len(calibration_units_list)
        calibration_units_list.extend(available_by_class[label][:remaining])
        if len(calibration_units_list) == n_calibration:
            break
    if len(calibration_units_list) != n_calibration:
        raise ValueError("no deterministic physical-unit D/C split can preserve two-class development")
    calibration_units = set(calibration_units_list)
    development_units = set(units["unit_id"]) - calibration_units
    development = frame.loc[frame["unit_id"].isin(development_units)].copy().reset_index(drop=True)
    calibration = frame.loc[frame["unit_id"].isin(calibration_units)].copy().reset_index(drop=True)
    if development["outcome"].nunique() != 2:
        raise ValueError("fallback D/C allocation lost two-class development support")
    return development, calibration, {
        "development_units": sorted(development_units),
        "calibration_units": sorted(calibration_units),
        "fraction_requested": fraction,
        "calibration_unit_count": len(calibration_units),
        "development_unit_count": len(development_units),
        "split_seed": stable_seed(seed, "development-calibration-single-class"),
        "calibration_class_status": "CALIBRATION_CLASS_SUPPORT_UNRESOLVED",
        "protection_admission_eligible": False,
    }


def assess_auxiliary_binary_eligibility(
    frame: pd.DataFrame,
    parameters: dict,
    domain: str,
) -> dict:
    """Check whether an auxiliary table can legally enter binary protection.

    This is deliberately a physical-unit check.  Auxiliary trajectory and
    transport tables remain reportable when they fail it, but must not block
    the eligible core-domain run.
    """
    units = frame.groupby("unit_id", sort=True)["outcome"].max()
    class_counts = {str(int(label)): int(count) for label, count in units.value_counts().items()}
    if units.nunique() < 2:
        return {
            "status": "UNRESOLVED",
            "eligibility": "INELIGIBLE_FOR_BINARY_PROTECTION",
            "reason": "SINGLE_CLASS_SUPPORT",
            "physical_units": int(units.size),
            "class_counts": class_counts,
            "core_gate_authority": False,
        }
    outer_folds = int(parameters["model.outer_folds"])
    minimum_d = int(parameters["model.minimum_development_units"])
    minimum_c = int(parameters["model.minimum_calibration_units"])
    minor_class_units = int(units.value_counts().min())
    # Each outer training split must retain two classes and leave legal D/C
    # support.  A minor class of one cannot satisfy even two grouped folds.
    if minor_class_units < max(2, outer_folds) or len(units) < minimum_d + minimum_c + 1:
        return {
            "status": "UNRESOLVED",
            "eligibility": "INELIGIBLE_FOR_BINARY_PROTECTION",
            "reason": "INSUFFICIENT_MINOR_CLASS_UNITS",
            "physical_units": int(units.size),
            "class_counts": class_counts,
            "required_minor_class_units": int(max(2, outer_folds)),
            "required_total_units": int(minimum_d + minimum_c + 1),
            "core_gate_authority": False,
        }
    return {
        "status": "ELIGIBLE",
        "eligibility": "ELIGIBLE_FOR_AUXILIARY_BINARY_PROTECTION",
        "reason": "SUPPORTED_TWO_CLASS_PHYSICAL_UNIT_SPLITS",
        "physical_units": int(units.size),
        "class_counts": class_counts,
        "core_gate_authority": False,
    }


def select_domain_candidate(
    frame: pd.DataFrame,
    domain: str,
    blocks: FeatureBlocks,
    epochs: int,
    seed: int,
    device: str,
    parameters: dict,
) -> tuple[str, dict]:
    """Select exactly one domain candidate using development units only."""
    candidates = domain_candidate_models(domain, parameters)
    y = frame["outcome"].to_numpy(dtype=int)
    groups = frame["unit_id"].to_numpy()
    unit_class_capacity = int(
        frame.groupby("unit_id", sort=True)["outcome"].max().value_counts().min()
    )
    if unit_class_capacity < 2:
        if len(candidates) != 1:
            raise ValueError(f"{domain}: development cannot identify a multi-candidate choice")
        return candidates[0], {
            "candidate_set": list(candidates),
            "selection_metric": "PREDECLARED_SINGLE_CANDIDATE_NO_INNER_CLASS_SUPPORT",
            "development_unit_ids": sorted(frame["unit_id"].unique()),
            "candidate_unit_log_losses": {},
            "candidate_mean_log_losses": {},
            "selected_candidate": candidates[0],
            "selection_tie_preference": list(parameters["model.model_selection_tie_preference"]),
            "selection_bootstrap_samples": 0,
            "selection_probabilities": {candidates[0]: 1.0},
            "selection_entropy": 0.0,
            "selection_status": "UNRESOLVED_INNER_CLASS_SUPPORT",
        }
    predictions = {name: np.full(len(frame), np.nan) for name in candidates}
    for fold, (train, test) in enumerate(
        grouped_folds(y, groups, parameters["model.inner_folds"], seed)
    ):
        training = frame.iloc[train]
        testing = frame.iloc[test]
        for name in candidates:
            fitted = fit_map_model(
                name,
                training,
                blocks,
                max(parameters["model.inner_min_epochs"], epochs // 2),
                stable_seed(seed, "candidate", name, fold),
                device,
                parameters,
            )
            predictions[name][test] = map_predict(name, fitted, testing, blocks)
    losses_by_model: dict[str, float] = {}
    unit_loss_rows: dict[str, dict[str, float]] = {}
    unit_ids = None
    for name, prediction in predictions.items():
        ids, values = unit_log_loss_values(prediction, y, groups)
        if unit_ids is None:
            unit_ids = ids
        elif not np.array_equal(unit_ids, ids):
            raise ValueError("candidate development unit identities disagree")
        unit_loss_rows[name] = {str(unit): float(value) for unit, value in zip(ids, values)}
        losses_by_model[name] = float(values.mean())
    preference = tuple(parameters["model.model_selection_tie_preference"])
    selected = min(
        candidates,
        key=lambda name: (losses_by_model[name], preference.index(name) if name in preference else len(preference)),
    )
    bootstrap_samples = int(parameters["model.model_selection_bootstrap_samples"])
    rng = np.random.default_rng(stable_seed(seed, "candidate-selection-bootstrap"))
    unit_array = np.asarray(unit_ids)
    selected_counts = {name: 0 for name in candidates}
    for _ in range(bootstrap_samples):
        sampled = rng.choice(unit_array, size=len(unit_array), replace=True)
        means = {
            name: float(np.mean([unit_loss_rows[name][str(unit)] for unit in sampled]))
            for name in candidates
        }
        chosen = min(
            candidates,
            key=lambda name: (means[name], preference.index(name) if name in preference else len(preference)),
        )
        selected_counts[chosen] += 1
    probabilities = {name: selected_counts[name] / bootstrap_samples for name in candidates}
    entropy = -sum(value * math.log(value) for value in probabilities.values() if value > 0)
    return selected, {
        "candidate_set": list(candidates),
        "selection_metric": "unit_mean_grouped_log_loss",
        "development_unit_ids": unit_array.tolist(),
        "candidate_unit_log_losses": unit_loss_rows,
        "candidate_mean_log_losses": losses_by_model,
        "selected_candidate": selected,
        "selection_tie_preference": list(preference),
        "selection_bootstrap_samples": bootstrap_samples,
        "selection_probabilities": probabilities,
        "selection_entropy": float(entropy),
        "selection_seed": stable_seed(seed, "candidate-selection-bootstrap"),
        "selection_status": "VERIFIED_DEVELOPMENT_SELECTION",
    }


def quality_reliability(frame: pd.DataFrame) -> tuple[np.ndarray, str]:
    required = [
        "quality_anchor",
        "quality_enhancement",
        "synchronization_quality",
        "modality_reliability_anchor",
        "modality_reliability_enhancement",
        "quality_status",
    ]
    if any(name not in frame for name in required):
        return np.zeros(len(frame), dtype=float), "QUALITY_UNRESOLVED"
    numeric = frame[required[:-1]].to_numpy(float)
    status = frame["quality_status"].astype(str)
    if not np.isfinite(numeric).all() or np.any((numeric < 0.0) | (numeric > 1.0)):
        return np.zeros(len(frame), dtype=float), "QUALITY_UNRESOLVED"
    if not status.eq("MEASURED_PRE_OUTCOME").all():
        return np.zeros(len(frame), dtype=float), "QUALITY_UNRESOLVED"
    reliability = np.sqrt(
        numeric[:, 1]
        * numeric[:, 2]
        * numeric[:, 4]
    )
    return np.clip(reliability, 0.0, 1.0), "QUALITY_VERIFIED"


def protect_one_candidate(
    calibration_rows: pd.DataFrame,
    selected_model: str,
    parameters: dict,
    seed: int,
) -> dict:
    """Calibrate one selected candidate against anchor at the registered NI margin."""
    if calibration_rows.empty:
        raise ValueError("protection calibration rows are empty")
    selected = calibration_rows.loc[calibration_rows["policy"].eq("protected_candidate")]
    anchor = calibration_rows.loc[calibration_rows["policy"].eq("anchor")]
    key = ["domain", "unit_id", "record_id"]
    selected_unit = selected.groupby(["unit_id"], sort=True)["realized_loss"].mean()
    anchor_unit = anchor.groupby(["unit_id"], sort=True)["realized_loss"].mean()
    if selected_unit.empty or not selected_unit.index.equals(anchor_unit.index):
        raise ValueError("selected and anchor calibration units are not paired")
    differences = (selected_unit - anchor_unit).to_numpy(float)
    if len(differences) < int(parameters["model.minimum_calibration_units"]):
        raise ValueError("protection calibration has too few physical units")
    rng = np.random.default_rng(stable_seed(seed, "protection-calibration"))
    samples = int(parameters["model.protection_bootstrap_samples"])
    bootstrap = np.empty(samples, dtype=float)
    for offset in range(0, samples, 2000):
        count = min(2000, samples - offset)
        indices = rng.integers(0, len(differences), size=(count, len(differences)))
        bootstrap[offset : offset + count] = differences[indices].mean(axis=1)
    confidence = float(parameters["model.protection_confidence_level"])
    upper = float(np.quantile(bootstrap, confidence, method=parameters["model.protection_quantile_method"]))
    margin = float(parameters["evidence.maximum_seed_delta"])
    admitted = bool(upper <= margin + NUMERICAL_TOLERANCE)
    return {
        "selected_candidate": selected_model,
        "calibration_unit_ids": selected_unit.index.tolist(),
        "unit_loss_differences": differences.tolist(),
        "mean_difference": float(differences.mean()),
        "upper_loss_difference": upper,
        "noninferiority_margin": margin,
        "confidence_level": confidence,
        "bootstrap_samples": samples,
        "bootstrap_seed": stable_seed(seed, "protection-calibration"),
        "resampling_unit": "physical_unit",
        "quantile_method": parameters["model.protection_quantile_method"],
        "admitted": admitted,
        "fallback_status": "SELECTED_CANDIDATE_ADMITTED" if admitted else "CALIBRATION_FALLBACK_NONINFERIORITY",
    }


def _archived_inner_model_weights(
    frame: pd.DataFrame,
    blocks: FeatureBlocks,
    epochs: int,
    seed: int,
    device: str,
    parameters: dict | None = None,
    registered_model_seed: int | None = None,
) -> tuple[dict[str, float], dict[str, float], dict]:
    if parameters is None:
        parameters = DEFAULT_MODEL_PARAMETERS
    model_names = tuple(parameters["model.names"])
    protected_models = tuple(parameters["model.protected_models"])
    y = frame["outcome"].to_numpy(dtype=int)
    groups = frame["unit_id"].to_numpy()
    prediction = {name: np.full(len(frame), np.nan) for name in model_names}
    for fold, (train, test) in enumerate(
        grouped_folds(y, groups, parameters["model.inner_folds"], seed)
    ):
        training = frame.iloc[train]
        testing = frame.iloc[test]
        for name in model_names:
            model = fit_map_model(
                name,
                training,
                blocks,
                max(parameters["model.inner_min_epochs"], epochs // 2),
                seed + 100 * fold + stable_seed(name),
                device,
                parameters,
            )
            prediction[name][test] = map_predict(name, model, testing, blocks)
    weights = equal_unit_class_weights(groups, y)
    losses = {
        name: float(log_loss(y, np.clip(values, 1e-9, 1 - 1e-9), sample_weight=weights, labels=[0, 1]))
        for name, values in prediction.items()
    }
    if registered_model_seed is None:
        registered_model_seed = parameters["model.seed"]
    protection_seed = stable_seed(
        registered_model_seed,
        seed,
        "simultaneous-confidence-stacking",
    )
    protected_weights, stacking_trace = _archived_decision_aligned_stacking(
        prediction,
        y,
        groups,
        protected_models,
        parameters,
        protection_seed,
    )
    stacking_trace["registered_model_seed"] = registered_model_seed
    stacking_trace["inner_selection_seed"] = seed
    return protected_weights, losses, stacking_trace


def realized_decision_losses(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    parameters: dict,
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    outcomes = np.asarray(outcomes, dtype=int)
    if probabilities.ndim != 1 or probabilities.shape != outcomes.shape:
        raise ValueError("probabilities and outcomes must be aligned vectors")
    if not np.isfinite(probabilities).all() or not np.all((probabilities >= 0.0) & (probabilities <= 1.0)):
        raise ValueError("probabilities must be finite values in [0, 1]")
    loss = {
        "unsafe_continue": parameters["decision.unsafe_continue_cost"],
        "unnecessary_intervention": parameters["decision.intervention_cost"],
        "refusal": parameters["decision.refusal_cost"],
    }
    realized = np.empty(len(probabilities), dtype=float)
    for index, (probability, outcome) in enumerate(zip(probabilities, outcomes)):
        decision = action_from_pmf_draws(
            np.asarray([probability]),
            np.asarray([1.0]),
            loss,
            parameters["decision.risk_budget"],
            parameters["decision.damage_alpha"],
        )
        realized[index] = {
            "CONTINUE": outcome * loss["unsafe_continue"],
            "INTERVENE": (1 - outcome) * loss["unnecessary_intervention"],
            "REFUSE": loss["refusal"],
        }[decision["action"]]
    return realized


def physical_unit_decision_losses(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    groups: np.ndarray,
    parameters: dict,
) -> tuple[np.ndarray, np.ndarray]:
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) != len(probabilities):
        raise ValueError("physical-unit groups must align with probabilities")
    unit_losses = (
        pd.DataFrame(
            {
                "unit_id": groups,
                "loss": realized_decision_losses(probabilities, outcomes, parameters),
            }
        )
        .groupby("unit_id", sort=False, as_index=False)["loss"]
        .mean()
    )
    return unit_losses["unit_id"].to_numpy(), unit_losses["loss"].to_numpy(dtype=float)


def unit_mean_decision_loss(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    groups: np.ndarray,
    parameters: dict,
) -> float:
    _, unit_losses = physical_unit_decision_losses(probabilities, outcomes, groups, parameters)
    return float(unit_losses.mean())


def _archived_simplex_grid(model_names: tuple[str, ...], step: float) -> list[dict[str, float]]:
    if len(model_names) != 3:
        raise ValueError("the active protected stacking contract requires exactly three models")
    denominator = int(round(1.0 / step))
    if denominator < 2 or not np.isclose(step * denominator, 1.0, atol=1e-12):
        raise ValueError("stacking grid step must exactly partition the unit simplex")
    grid = []
    for first in range(denominator + 1):
        for second in range(denominator - first + 1):
            counts = (first, second, denominator - first - second)
            grid.append(
                {name: count / denominator for name, count in zip(model_names, counts)}
            )
    return grid


def _archived_candidate_physical_unit_losses(
    prediction: dict[str, np.ndarray],
    outcomes: np.ndarray,
    groups: np.ndarray,
    protected_models: tuple[str, ...],
    candidates: list[dict[str, float]],
    parameters: dict,
) -> tuple[np.ndarray, np.ndarray]:
    unit_ids = None
    columns = []
    for candidate in candidates:
        probability = sum(candidate[name] * prediction[name] for name in protected_models)
        candidate_units, losses = physical_unit_decision_losses(
            probability,
            outcomes,
            groups,
            parameters,
        )
        if unit_ids is None:
            unit_ids = candidate_units
        elif not np.array_equal(unit_ids, candidate_units):
            raise RuntimeError("candidate loss columns do not share the same physical units")
        columns.append(losses)
    if unit_ids is None:
        raise ValueError("stacking candidate set is empty")
    return unit_ids, np.column_stack(columns)


def _archived_simultaneous_confidence_protection(
    candidate_losses: np.ndarray,
    anchor_index: int,
    confidence_level: float,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, object]:
    candidate_losses = np.asarray(candidate_losses, dtype=float)
    if candidate_losses.ndim != 2 or candidate_losses.shape[0] < 2 or candidate_losses.shape[1] < 1:
        raise ValueError("protection requires at least two physical units and one candidate")
    if not np.isfinite(candidate_losses).all():
        raise ValueError("candidate physical-unit losses must be finite")
    if not 0 <= anchor_index < candidate_losses.shape[1]:
        raise ValueError("anchor candidate index is invalid")
    if isinstance(confidence_level, bool) or not isinstance(confidence_level, (int, float)):
        raise TypeError("stacking protection confidence level must be numeric")
    if not np.isfinite(confidence_level) or not 0.5 <= confidence_level < 1.0:
        raise ValueError("stacking protection confidence level must be in [0.5, 1)")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int):
        raise TypeError("stacking protection bootstrap samples must be an integer")
    if bootstrap_samples < 1:
        raise ValueError("stacking protection bootstrap samples must be positive")

    mean_losses = candidate_losses.mean(axis=0)
    differences = candidate_losses - candidate_losses[:, [anchor_index]]
    mean_differences = differences.mean(axis=0)
    rng = np.random.default_rng(bootstrap_seed)
    maximum_centered_deviations = np.empty(bootstrap_samples, dtype=float)
    for replicate in range(bootstrap_samples):
        sampled_units = rng.integers(0, candidate_losses.shape[0], size=candidate_losses.shape[0])
        bootstrap_differences = differences[sampled_units].mean(axis=0)
        maximum_centered_deviations[replicate] = np.max(
            bootstrap_differences - mean_differences
        )
    critical_value = float(
        np.quantile(maximum_centered_deviations, confidence_level, method="higher")
    )
    upper_bounds = mean_differences + critical_value
    admissible = upper_bounds <= NUMERICAL_TOLERANCE
    admissible[anchor_index] = True
    return {
        "mean_losses": mean_losses,
        "mean_differences_from_anchor": mean_differences,
        "upper_bounds": upper_bounds,
        "admissible": admissible,
        "critical_value": critical_value,
        "maximum_centered_deviation_min": float(maximum_centered_deviations.min()),
        "maximum_centered_deviation_max": float(maximum_centered_deviations.max()),
    }


def _archived_decision_aligned_stacking(
    prediction: dict[str, np.ndarray],
    outcomes: np.ndarray,
    groups: np.ndarray,
    protected_models: tuple[str, ...],
    parameters: dict,
    protection_seed: int,
) -> tuple[dict[str, float], dict]:
    preference = tuple(parameters["model.stacking_tie_preference"])
    if set(preference) != set(protected_models) or preference[0] != "anchor":
        raise ValueError("stacking tie preference must cover protected models and prefer anchor first")
    candidates = _archived_simplex_grid(protected_models, parameters["model.stacking_grid_step"])
    anchor_weights = {
        name: float(name == "anchor")
        for name in protected_models
    }
    anchor_matches = [index for index, candidate in enumerate(candidates) if candidate == anchor_weights]
    if len(anchor_matches) != 1:
        raise RuntimeError("protected simplex must contain exactly one anchor-only candidate")
    anchor_index = anchor_matches[0]
    unit_ids, candidate_losses = _archived_candidate_physical_unit_losses(
        prediction,
        outcomes,
        groups,
        protected_models,
        candidates,
        parameters,
    )
    protection = _archived_simultaneous_confidence_protection(
        candidate_losses,
        anchor_index,
        parameters["model.stacking_protection_confidence_level"],
        parameters["model.stacking_protection_bootstrap_samples"],
        protection_seed,
    )
    admissible_indices = np.flatnonzero(protection["admissible"])
    admissible_losses = protection["mean_losses"][admissible_indices]
    minimum = float(admissible_losses.min())
    tied_indices = [
        int(index)
        for index in admissible_indices
        if np.isclose(protection["mean_losses"][index], minimum, atol=NUMERICAL_TOLERANCE, rtol=0.0)
    ]
    selected_index = min(
        tied_indices,
        key=lambda index: tuple(-candidates[index][name] for name in preference),
    )
    selected = candidates[selected_index]
    non_anchor_admissible = [index for index in admissible_indices if index != anchor_index]
    if not non_anchor_admissible:
        fallback_status = "NO_NON_ANCHOR_ADMISSIBLE"
    elif selected_index == anchor_index:
        fallback_status = "ANCHOR_SELECTED_WITH_ADMISSIBLE_ALTERNATIVES"
    else:
        fallback_status = "NON_ANCHOR_SELECTED"
    model_decision_losses = {
        name: unit_mean_decision_loss(prediction[name], outcomes, groups, parameters)
        for name in protected_models
    }
    candidate_bounds = [
        {
            "candidate_index": index,
            "weights": candidate,
            "mean_decision_loss": float(protection["mean_losses"][index]),
            "mean_loss_difference_from_anchor": float(
                protection["mean_differences_from_anchor"][index]
            ),
            "simultaneous_upper_loss_difference": float(protection["upper_bounds"][index]),
            "admissible": bool(protection["admissible"][index]),
            "anchor_only": index == anchor_index,
        }
        for index, candidate in enumerate(candidates)
    ]
    return selected, {
        "objective": "minimum physical-unit mean registered decision loss among simultaneous-confidence-admissible candidates",
        "grid_step": parameters["model.stacking_grid_step"],
        "candidate_count": len(candidates),
        "physical_unit_count": len(unit_ids),
        "inner_physical_unit_ids": unit_ids.tolist(),
        "candidate_unit_loss_matrix": candidate_losses.tolist(),
        "candidate_unit_loss_matrix_orientation": "physical_unit_by_candidate_index",
        "minimum_decision_loss": minimum,
        "unprotected_minimum_decision_loss": float(protection["mean_losses"].min()),
        "tied_minimizers": len(tied_indices),
        "tie_preference": list(preference),
        "protected_model_decision_losses": model_decision_losses,
        "protection_confidence_level": parameters["model.stacking_protection_confidence_level"],
        "protection_bootstrap_samples": parameters["model.stacking_protection_bootstrap_samples"],
        "protection_bootstrap_seed": protection_seed,
        "protection_resampling_unit": "physical_unit",
        "protection_quantile_method": "higher",
        "simultaneous_critical_value": protection["critical_value"],
        "maximum_centered_deviation_min": protection["maximum_centered_deviation_min"],
        "maximum_centered_deviation_max": protection["maximum_centered_deviation_max"],
        "anchor_candidate_index": anchor_index,
        "selected_candidate_index": selected_index,
        "admissible_candidate_count": len(admissible_indices),
        "admissible_non_anchor_candidate_count": len(non_anchor_admissible),
        "anchor_fallback_used": not non_anchor_admissible,
        "fallback_status": fallback_status,
        "candidate_bounds": candidate_bounds,
    }


def _archived_policy_memberships(name: str, protected_weights: dict[str, float]) -> tuple[tuple[str, float], ...]:
    """Map one fitted model to its distinct result-contract policy rows."""
    if name == "anchor":
        return (
            ("anchor", 1.0),
            ("protected_enhanced", protected_weights["anchor"]),
        )
    if name == "enhancement":
        return (("enhancement_ablation", 1.0),)
    if name in protected_weights:
        return (("protected_enhanced", protected_weights[name]),)
    raise ValueError(f"model is absent from the active policy contract: {name}")


def input_uncertainty_scale(frame: pd.DataFrame, features: list[str], fraction: float) -> np.ndarray:
    scale = frame[features].std(ddof=1).to_numpy(dtype=float)
    return np.where(np.isfinite(scale), fraction * scale, 0.0)


def _legacy_posterior_oof(
    frame: pd.DataFrame,
    domain: str,
    training_draws: int,
    parameter_draws: int,
    input_draws: int,
    input_noise_fraction: float,
    epochs: int,
    folds: int,
    seed: int,
    device: str,
    parameters: dict | None = None,
    registered_model_seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if parameters is None:
        parameters = DEFAULT_MODEL_PARAMETERS
    model_names = tuple(parameters["model.names"])
    protected_models = tuple(parameters["model.protected_models"])
    blocks = FeatureBlocks(
        anchor=sorted(name for name in frame if name.startswith("anchor__")),
        enhancement=sorted(name for name in frame if name.startswith("enhancement__")),
    )
    y = frame["outcome"].to_numpy(dtype=int)
    groups = frame["unit_id"].to_numpy()
    long_rows: list[dict[str, object]] = []
    fold_trace = []
    for outer_fold, (train_index, test_index) in enumerate(grouped_folds(y, groups, folds, seed)):
        training = frame.iloc[train_index].reset_index(drop=True)
        testing = frame.iloc[test_index].reset_index(drop=True)
        model_weights, inner_losses, stacking_trace = _archived_inner_model_weights(
            training,
            blocks,
            epochs,
            seed + outer_fold * 10000,
            device,
            parameters,
            registered_model_seed,
        )
        anchor_scale = input_uncertainty_scale(training, blocks.anchor, input_noise_fraction)
        enhancement_scale = input_uncertainty_scale(training, blocks.enhancement, input_noise_fraction)
        for training_draw in range(training_draws):
            draw_seed = stable_seed(seed, domain, outer_fold, training_draw)
            rng = np.random.default_rng(draw_seed)
            bootstrap = bootstrap_units(training, rng, parameters["model.bootstrap_attempts"])
            fitted = {
                name: fit_map_model(
                    name,
                    bootstrap,
                    blocks,
                    epochs,
                    draw_seed + stable_seed(name),
                    device,
                    parameters,
                )
                for name in model_names
            }
            for input_draw in range(input_draws):
                perturbed = testing.copy()
                perturbed.loc[:, blocks.anchor] = (
                    testing[blocks.anchor].to_numpy(float)
                    + rng.normal(size=(len(testing), len(blocks.anchor))) * anchor_scale
                )
                perturbed.loc[:, blocks.enhancement] = (
                    testing[blocks.enhancement].to_numpy(float)
                    + rng.normal(size=(len(testing), len(blocks.enhancement))) * enhancement_scale
                )
                for name, model in fitted.items():
                    if name == "gated_fusion":
                        probabilities, gates = model.predict_draws(
                            perturbed[blocks.anchor].to_numpy(float),
                            perturbed[blocks.enhancement].to_numpy(float),
                            parameter_draws,
                            draw_seed + input_draw * 1000,
                        )
                    else:
                        probabilities = model.predict_draws(
                            perturbed[blocks.for_model(name)].to_numpy(float), parameter_draws, rng
                        )
                        gates = np.full_like(probabilities, np.nan)
                    for policy, model_weight in _archived_policy_memberships(name, model_weights):
                        within_model_draw_weight = 1.0 / (
                            training_draws * input_draws * parameter_draws
                        )
                        draw_weight = model_weight * within_model_draw_weight
                        for parameter_draw in range(parameter_draws):
                            for row_index, record in perturbed.reset_index(drop=True).iterrows():
                                long_rows.append(
                                    {
                                        "domain": domain,
                                        "unit_id": record["unit_id"],
                                        "record_id": record["record_id"],
                                        "outcome": int(record["outcome"]),
                                        "outer_fold": outer_fold,
                                        "policy": policy,
                                        "model": name,
                                        "training_draw": training_draw,
                                        "parameter_draw": parameter_draw,
                                        "input_draw": input_draw,
                                        "pmf_event": float(probabilities[parameter_draw, row_index]),
                                        "draw_weight": draw_weight,
                                        "within_model_draw_weight": within_model_draw_weight,
                                        "gate_mean": float(gates[parameter_draw, row_index]),
                                    }
                                )
        fold_trace.append(
            {
                "outer_fold": outer_fold,
                "fit_units": sorted(training["unit_id"].unique()),
                "evaluation_units": sorted(testing["unit_id"].unique()),
                "overlap": sorted(set(training["unit_id"]) & set(testing["unit_id"])),
                "protected_model_weights": model_weights,
                "inner_log_losses": inner_losses,
                "decision_aligned_stacking": stacking_trace,
            }
        )
    draws = pd.DataFrame(long_rows)
    weight_sums = draws.groupby(["record_id", "policy"], sort=False)["draw_weight"].sum()
    if not np.allclose(weight_sums.to_numpy(), 1.0, atol=1e-10):
        raise RuntimeError(f"{domain}: posterior draw weights do not sum to one")
    if not draws["pmf_event"].between(0.0, 1.0).all():
        raise RuntimeError(f"{domain}: invalid PMF draw")
    summaries = (
        draws.assign(weighted_probability=lambda x: x["pmf_event"] * x["draw_weight"])
        .groupby(["domain", "unit_id", "record_id", "outcome", "policy"], sort=False)
        .agg(
            probability_event=("weighted_probability", "sum"),
            probability_min=("pmf_event", "min"),
            probability_max=("pmf_event", "max"),
            posterior_draw_rows=("pmf_event", "size"),
        )
        .reset_index()
    )
    summaries["pmf_no_event"] = 1.0 - summaries["probability_event"]
    summaries["pmf_event"] = summaries["probability_event"]
    trace = {
        "domain": domain,
        "dataset_ids": sorted(frame["dataset_id"].astype(str).unique()),
        "declared_roles": sorted(frame["role"].astype(str).unique()),
        "physical_unit_key": "unit_id",
        "physical_units": int(frame["unit_id"].nunique()),
        "nested_records": int(len(frame)),
        "outer_folds": fold_trace,
        "uncertainty_sources": {
            "training_data": {"method": "physical-unit bootstrap", "draws": training_draws},
            "class_assignment": {"method": "retained binary posterior predictive PMF", "classes": 2},
            "model_choice": {
                "method": "inner-grouped physical-unit simultaneous-confidence-protected decision-aligned stacking",
                "models": list(protected_models),
                "enhancement_only_is_deployment_member": False,
                "confidence_level": parameters["model.stacking_protection_confidence_level"],
                "bootstrap_samples": parameters["model.stacking_protection_bootstrap_samples"],
            },
            "parameter": {"method": "Laplace coefficient draws or gated-network dropout draws", "draws": parameter_draws},
            "new_input": {
                "method": "declared exploratory Gaussian feature perturbation",
                "draws": input_draws,
                "scale_fraction_of_fit_sd": input_noise_fraction,
                "claim_boundary": "sensitivity model, not a calibrated physical standard uncertainty",
            },
        },
    }
    return summaries, draws, trace


def posterior_draw_table(
    frame: pd.DataFrame,
    fitted_models: list[dict[str, object]],
    blocks: FeatureBlocks,
    model_names: tuple[str, ...],
    selected_model: str,
    ablation_model: str,
    quality_weight: np.ndarray,
    admitted: bool,
    training_draws: int,
    parameter_draws: int,
    input_draws: int,
    input_noise_fraction: float,
    seed: int,
    device: str,
    calibration: bool,
) -> pd.DataFrame:
    """Emit posterior draws with explicit policy/model roles for one partition."""
    anchor_scale = input_uncertainty_scale(frame, blocks.anchor, input_noise_fraction)
    enhancement_scale = input_uncertainty_scale(frame, blocks.enhancement, input_noise_fraction)
    rows: list[dict[str, object]] = []
    weight = 1.0 / (training_draws * parameter_draws * input_draws)
    for training_draw, fitted in enumerate(fitted_models):
        draw_seed = stable_seed(seed, "posterior", training_draw)
        rng = np.random.default_rng(draw_seed)
        for input_draw in range(input_draws):
            perturbed = frame.copy()
            perturbed.loc[:, blocks.anchor] = (
                frame[blocks.anchor].to_numpy(float)
                + rng.normal(size=(len(frame), len(blocks.anchor))) * anchor_scale
            )
            perturbed.loc[:, blocks.enhancement] = (
                frame[blocks.enhancement].to_numpy(float)
                + rng.normal(size=(len(frame), len(blocks.enhancement))) * enhancement_scale
            )
            raw: dict[str, np.ndarray] = {}
            gates: dict[str, np.ndarray] = {}
            for name in model_names:
                estimator = fitted[name]
                if name == "gated_fusion":
                    probabilities, gate_values = estimator.predict_draws(
                        perturbed[blocks.anchor].to_numpy(float),
                        perturbed[blocks.enhancement].to_numpy(float),
                        parameter_draws,
                        draw_seed + input_draw * 1000,
                    )
                    gates[name] = gate_values
                else:
                    probabilities = estimator.predict_draws(
                        perturbed[blocks.for_model(name)].to_numpy(float), parameter_draws, rng
                    )
                    gates[name] = np.full_like(probabilities, np.nan)
                raw[name] = probabilities
            adjusted_selected = (
                quality_weight[None, :] * raw[selected_model]
                + (1.0 - quality_weight[None, :]) * raw["anchor"]
            )
            for name in model_names:
                probabilities = adjusted_selected if name == selected_model else raw[name]
                if calibration:
                    policies = ("anchor",) if name == "anchor" else (
                        ("protected_candidate",) if name == selected_model else ()
                    )
                elif name == "anchor":
                    policies = ("anchor",) + (("protected_enhanced",) if not admitted else ())
                elif name == selected_model and admitted:
                    policies = ("protected_enhanced",)
                elif name == ablation_model:
                    policies = ("enhancement_ablation",)
                else:
                    policies = ()
                for policy in policies:
                    for parameter_draw in range(parameter_draws):
                        for row_index, record in perturbed.reset_index(drop=True).iterrows():
                            rows.append(
                                {
                                    "domain": record["domain"],
                                    "unit_id": record["unit_id"],
                                    "record_id": record["record_id"],
                                    "outcome": int(record["outcome"]),
                                    "policy": policy,
                                    "model": name,
                                    "training_draw": training_draw,
                                    "parameter_draw": parameter_draw,
                                    "input_draw": input_draw,
                                    "pmf_event": float(probabilities[parameter_draw, row_index]),
                                    "draw_weight": weight,
                                    "within_model_draw_weight": weight,
                                    "gate_mean": float(gates[name][parameter_draw, row_index]),
                                    "modality_reliability_weight": float(quality_weight[row_index]),
                                }
                            )
    return pd.DataFrame(rows)


def posterior_oof(
    frame: pd.DataFrame,
    domain: str,
    training_draws: int,
    parameter_draws: int,
    input_draws: int,
    input_noise_fraction: float,
    epochs: int,
    folds: int,
    seed: int,
    device: str,
    parameters: dict | None = None,
    registered_model_seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Grouped outer evaluation with D/C two-layer protection and one candidate."""
    if parameters is None:
        parameters = DEFAULT_MODEL_PARAMETERS
    model_names = tuple(parameters["model.names"])
    blocks = FeatureBlocks(
        anchor=sorted(name for name in frame if name.startswith("anchor__")),
        enhancement=sorted(name for name in frame if name.startswith("enhancement__")),
    )
    if not blocks.anchor or not blocks.enhancement:
        raise ValueError(f"{domain}: anchor and enhancement feature blocks are required")
    y = frame["outcome"].to_numpy(dtype=int)
    groups = frame["unit_id"].to_numpy()
    long_rows: list[pd.DataFrame] = []
    fold_trace: list[dict] = []
    for outer_fold, (train_index, test_index) in enumerate(grouped_folds(y, groups, folds, seed)):
        outer_training = frame.iloc[train_index].reset_index(drop=True)
        evaluation = frame.iloc[test_index].reset_index(drop=True)
        development, calibration, split_trace = split_development_calibration(
            outer_training,
            parameters["model.outer_training_calibration_fraction"],
            stable_seed(seed, domain, outer_fold),
            parameters,
        )
        selected_model, selection_trace = select_domain_candidate(
            development,
            domain,
            blocks,
            epochs,
            stable_seed(seed, domain, outer_fold, "selection"),
            device,
            parameters,
        )
        if domain == "milling":
            ablation_model = "gated_fusion"
        elif domain == "battery":
            ablation_model = "enhancement"
        else:
            ablation_model = "concatenation" if selected_model != "concatenation" else "enhancement"
        fitted_models: list[dict[str, object]] = []
        for training_draw in range(training_draws):
            draw_seed = stable_seed(seed, domain, outer_fold, "fit", training_draw)
            bootstrap = bootstrap_units(
                development,
                np.random.default_rng(draw_seed),
                parameters["model.bootstrap_attempts"],
            )
            fitted_models.append(
                {
                    name: fit_map_model(name, bootstrap, blocks, epochs, draw_seed + stable_seed(name), device, parameters)
                    for name in model_names
                }
            )
        calibration_quality, calibration_quality_status = quality_reliability(calibration)
        calibration_draws = posterior_draw_table(
            calibration,
            fitted_models,
            blocks,
            model_names,
            selected_model,
            ablation_model,
            calibration_quality,
            False,
            training_draws,
            parameter_draws,
            input_draws,
            input_noise_fraction,
            stable_seed(seed, domain, outer_fold, "calibration"),
            device,
            calibration=True,
        )
        calibration_rows = attach_policy(calibration_draws, {
            "loss": {
                "unsafe_continue": parameters["decision.unsafe_continue_cost"],
                "unnecessary_intervention": parameters["decision.intervention_cost"],
                "refusal": parameters["decision.refusal_cost"],
            },
            "risk_budget": parameters["decision.risk_budget"],
            "damage_alpha": parameters["decision.damage_alpha"],
        })
        if not split_trace.get("protection_admission_eligible", False):
            protection_trace = {
                "selected_candidate": selected_model,
                "admitted": False,
                "fallback_status": "CALIBRATION_CLASS_SUPPORT_UNRESOLVED_ANCHOR_FALLBACK",
                "quality_status": calibration_quality_status,
                "calibration_class_status": split_trace["calibration_class_status"],
            }
        elif selection_trace.get("selection_status") != "VERIFIED_DEVELOPMENT_SELECTION":
            protection_trace = {
                "selected_candidate": selected_model,
                "admitted": False,
                "fallback_status": "DEVELOPMENT_SELECTION_UNRESOLVED",
                "quality_status": calibration_quality_status,
            }
        elif calibration_quality_status != "QUALITY_VERIFIED":
            protection_trace = {
                "selected_candidate": selected_model,
                "admitted": False,
                "fallback_status": "QUALITY_FALLBACK_ANCHOR",
                "quality_status": calibration_quality_status,
            }
        else:
            calibration_rows = calibration_rows.rename(columns={"protected_candidate": "protected_candidate"})
            protection_trace = protect_one_candidate(
                calibration_rows,
                selected_model,
                parameters,
                stable_seed(seed, domain, outer_fold),
            )
            protection_trace["quality_status"] = calibration_quality_status
        evaluation_quality, evaluation_quality_status = quality_reliability(evaluation)
        admitted = bool(protection_trace.get("admitted", False)) and evaluation_quality_status == "QUALITY_VERIFIED"
        evaluation_draws = posterior_draw_table(
            evaluation,
            fitted_models,
            blocks,
            model_names,
            selected_model,
            ablation_model,
            evaluation_quality,
            admitted,
            training_draws,
            parameter_draws,
            input_draws,
            input_noise_fraction,
            stable_seed(seed, domain, outer_fold, "evaluation"),
            device,
            calibration=False,
        )
        evaluation_draws["outer_fold"] = outer_fold
        evaluation_draws["selected_candidate"] = selected_model
        evaluation_draws["protection_admitted"] = admitted
        evaluation_draws["quality_status"] = evaluation_quality_status
        long_rows.append(evaluation_draws)
        fold_trace.append(
            {
                "outer_fold": outer_fold,
                "fit_units": sorted(outer_training["unit_id"].unique()),
                "model_development_units": split_trace["development_units"],
                "protection_calibration_units": split_trace["calibration_units"],
                "evaluation_units": sorted(evaluation["unit_id"].unique()),
                "overlap": sorted(set(outer_training["unit_id"]) & set(evaluation["unit_id"])),
                "selected_candidate": selected_model,
                "development_selection": selection_trace,
                "protection_calibration": protection_trace,
                "calibration_quality_status": calibration_quality_status,
                "evaluation_quality_status": evaluation_quality_status,
                "candidate_count_at_protection": 1,
                "calibration_class_status": split_trace["calibration_class_status"],
                "outer_outcome_hidden_until_action": True,
            }
        )
    draws = pd.concat(long_rows, ignore_index=True)
    if not draws["pmf_event"].between(0.0, 1.0).all():
        raise RuntimeError(f"{domain}: invalid posterior predictive PMF")
    summaries = (
        draws.assign(weighted_probability=lambda x: x["pmf_event"] * x["draw_weight"])
        .groupby(["domain", "unit_id", "record_id", "outcome", "policy", "model"], sort=False)
        .agg(
            probability_event=("weighted_probability", "sum"),
            probability_min=("pmf_event", "min"),
            probability_max=("pmf_event", "max"),
            posterior_draw_rows=("pmf_event", "size"),
        )
        .reset_index()
    )
    summaries["pmf_no_event"] = 1.0 - summaries["probability_event"]
    summaries["pmf_event"] = summaries["probability_event"]
    trace = {
        "domain": domain,
        "dataset_ids": sorted(frame["dataset_id"].astype(str).unique()),
        "declared_roles": sorted(frame["role"].astype(str).unique()),
        "physical_unit_key": "unit_id",
        "physical_units": int(frame["unit_id"].nunique()),
        "nested_records": int(len(frame)),
        "outer_folds": fold_trace,
        "uncertainty_sources": {
            "training_data": {"method": "development physical-unit bootstrap", "draws": training_draws},
            "class_assignment": {"method": "retained binary posterior predictive PMF", "classes": 2},
            "model_choice": {"method": "development unit-bootstrap selection trajectory", "protected_candidate_per_fold": True},
            "parameter": {"method": "Laplace coefficient draws or gated-network dropout draws", "draws": parameter_draws},
            "new_input": {"method": "declared exploratory Gaussian feature perturbation", "draws": input_draws, "claim_boundary": "sensitivity model, not calibrated standard uncertainty"},
            "modality_reliability": {"method": "pre-outcome quality, synchronization, and reliability weighted selected probability"},
        },
    }
    return summaries, draws, trace


def action_from_pmf_draws(
    probabilities: np.ndarray,
    weights: np.ndarray,
    loss: dict[str, float],
    risk_budget: float,
    damage_alpha: float,
) -> dict[str, object]:
    probabilities = np.asarray(probabilities, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if probabilities.ndim != 1 or len(probabilities) == 0 or probabilities.shape != weights.shape:
        raise ValueError("PMF draws and weights must be aligned nonempty vectors")
    if not np.isfinite(probabilities).all() or not probabilities.size or not np.all(probabilities >= 0) or not np.all(probabilities <= 1):
        raise ValueError("invalid PMF draws")
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("invalid posterior weights")
    weights = weights / weights.sum()
    draw_losses = {
        "CONTINUE": probabilities * loss["unsafe_continue"],
        "INTERVENE": (1.0 - probabilities) * loss["unnecessary_intervention"],
        "REFUSE": np.full(len(probabilities), loss["refusal"]),
    }
    expected = {action: float(np.sum(weights * values)) for action, values in draw_losses.items()}
    damage = {action: float(np.sum(weights * (values > risk_budget))) for action, values in draw_losses.items()}
    action_order = ("CONTINUE", "INTERVENE", "REFUSE")
    safe = [
        action for action in action_order
        if damage[action] <= damage_alpha + NUMERICAL_TOLERANCE
    ]
    if "REFUSE" not in safe:
        raise ValueError("registered refusal action is not safe under the configured risk budget")
    minimum_expected = min(expected[name] for name in safe)
    tied = [
        name for name in safe
        if expected[name] <= minimum_expected + NUMERICAL_TOLERANCE
    ]
    action = min(tied, key=action_order.index)
    return {
        "action": action,
        "expected_losses": expected,
        "damage_probabilities": damage,
        "safe_actions": safe,
    }


def validate_policy_reachability(config: dict) -> list[str]:
    """Reject a cost/budget contract that makes any registered action unreachable."""
    reached = set()
    for probability in np.linspace(0.0, 1.0, config["reachability_grid_points"]):
        decision = action_from_pmf_draws(
            np.asarray([probability]),
            np.asarray([1.0]),
            config["loss"],
            config["risk_budget"],
            config["damage_alpha"],
        )
        reached.add(str(decision["action"]))
    missing = set(("CONTINUE", "INTERVENE", "REFUSE")) - reached
    if missing:
        raise ValueError(f"policy cost/budget contract makes registered actions unreachable: {sorted(missing)}")
    return sorted(reached)


def attach_policy(draws: pd.DataFrame, config: dict) -> pd.DataFrame:
    rows = []
    grouping = ["domain", "unit_id", "record_id", "outcome", "policy"]
    if "model" in draws.columns:
        grouping.append("model")
    for keys, part in draws.groupby(grouping, sort=False):
        decision = action_from_pmf_draws(
            part["pmf_event"].to_numpy(float),
            part["draw_weight"].to_numpy(float),
            config["loss"],
            config["risk_budget"],
            config["damage_alpha"],
        )
        values = dict(zip(grouping, keys if isinstance(keys, tuple) else (keys,)))
        domain = values["domain"]
        unit_id = values["unit_id"]
        record_id = values["record_id"]
        outcome = values["outcome"]
        policy = values["policy"]
        action = decision["action"]
        realized = {
            "CONTINUE": outcome * config["loss"]["unsafe_continue"],
            "INTERVENE": (1 - outcome) * config["loss"]["unnecessary_intervention"],
            "REFUSE": config["loss"]["refusal"],
        }[action]
        rows.append(
            {
                "domain": domain,
                "unit_id": unit_id,
                "record_id": record_id,
                "outcome": int(outcome),
                "policy": policy,
                "model": values.get("model", "unspecified"),
                "action": action,
                "realized_loss": float(realized),
                "retained": int(action != "REFUSE"),
                "expected_loss_continue": decision["expected_losses"]["CONTINUE"],
                "expected_loss_intervene": decision["expected_losses"]["INTERVENE"],
                "expected_loss_refuse": decision["expected_losses"]["REFUSE"],
                "damage_probability_continue": decision["damage_probabilities"]["CONTINUE"],
                "damage_probability_intervene": decision["damage_probabilities"]["INTERVENE"],
                "damage_probability_refuse": decision["damage_probabilities"]["REFUSE"],
            }
        )
    return pd.DataFrame(rows)


def summarize_policy(rows: pd.DataFrame) -> dict:
    unit_rows = (
        rows.groupby(["domain", "unit_id", "policy"], sort=True)
        .agg(
            records=("record_id", "size"),
            mean_loss=("realized_loss", "mean"),
            retention=("retained", "mean"),
            refusal_fraction=("action", lambda x: float(x.eq("REFUSE").mean())),
            adverse_continue=("outcome", lambda y: 0),
        )
        .reset_index()
    )
    adverse = (
        rows.assign(adverse=lambda x: (x["action"].eq("CONTINUE") & x["outcome"].eq(1)).astype(int))
        .groupby(["domain", "unit_id", "policy"], sort=True)["adverse"]
        .max()
        .reset_index(drop=True)
    )
    unit_rows["adverse_continue"] = adverse
    summaries = []
    for (domain, policy), part in unit_rows.groupby(["domain", "policy"], sort=True):
        summaries.append(
            {
                "domain": domain,
                "policy": policy,
                "physical_units": int(len(part)),
                "mean_unit_loss": float(part["mean_loss"].mean()),
                "mean_unit_retention": float(part["retention"].mean()),
                "mean_unit_refusal_fraction": float(part["refusal_fraction"].mean()),
                "adverse_continue_units": int(part["adverse_continue"].sum()),
            }
        )
    return {"unit_rows": unit_rows.to_dict(orient="records"), "summaries": summaries}


def break_even_acquisition_costs(rows: pd.DataFrame) -> list[dict]:
    unit = (
        rows.loc[rows["policy"].isin(["anchor", "protected_enhanced"])]
        .groupby(["domain", "unit_id", "policy"], sort=True)["realized_loss"]
        .mean()
        .unstack("policy")
    )
    if set(unit.columns) != {"anchor", "protected_enhanced"} or unit.isna().any().any():
        raise ValueError("paired anchor/protected unit losses are required for break-even cost")
    result = []
    for domain, part in unit.groupby(level="domain", sort=True):
        difference = part["protected_enhanced"] - part["anchor"]
        delta = float(difference.mean())
        result.append(
            {
                "domain": domain,
                "physical_units": int(len(part)),
                "protected_enhanced_minus_anchor_at_zero_acquisition_cost": delta,
                "break_even_acquisition_cost": -delta,
                "unit": "normalized loss per physical unit",
            }
        )
    return result


def ablation_summary(draws: pd.DataFrame) -> list[dict]:
    model_draws = draws.drop_duplicates(
        [
            "domain",
            "unit_id",
            "record_id",
            "outcome",
            "outer_fold",
            "model",
            "training_draw",
            "parameter_draw",
            "input_draw",
        ]
    )
    model_rows = (
        model_draws.assign(
            weighted=lambda x: x["pmf_event"] * x["within_model_draw_weight"]
        )
        .groupby(["domain", "unit_id", "record_id", "outcome", "model"], sort=False)
        .agg(weighted=("weighted", "sum"), weight=("within_model_draw_weight", "sum"))
        .reset_index()
    )
    model_rows["probability"] = model_rows["weighted"] / model_rows["weight"]
    result = []
    for (domain, name), part in model_rows.groupby(["domain", "model"], sort=True):
        weights = equal_unit_class_weights(part["unit_id"].to_numpy(), part["outcome"].to_numpy(int))
        probability = np.clip(part["probability"].to_numpy(float), 1e-9, 1 - 1e-9)
        outcome = part["outcome"].to_numpy(int)
        result.append(
            {
                "domain": domain,
                "model": name,
                "physical_units": int(part["unit_id"].nunique()),
                "group_weighted_log_loss": float(log_loss(outcome, probability, sample_weight=weights, labels=[0, 1])),
                "group_weighted_brier": float(np.average(np.square(probability - outcome), weights=weights)),
            }
        )
    return result


def run(args: argparse.Namespace, registered_seed: int | None = None) -> dict:
    input_root = Path(args.input_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    registry = PARAMETERS.load_registry(getattr(args, "parameters", DEFAULT_PARAMETERS))
    parameters = registry.for_consumer("model")
    seed = parameters["model.seed"] if registered_seed is None else registered_seed
    if seed not in parameters["evidence.seeds"]:
        raise ValueError("requested seed is absent from the registered evidence seed set")
    device = parameters["model.device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    config = {
        "model_id": "FARC-R5-INTEGRATED-PMF",
        "loss": {
            "unsafe_continue": parameters["decision.unsafe_continue_cost"],
            "unnecessary_intervention": parameters["decision.intervention_cost"],
            "refusal": parameters["decision.refusal_cost"],
        },
        "risk_budget": parameters["decision.risk_budget"],
        "damage_alpha": parameters["decision.damage_alpha"],
        "reachability_grid_points": parameters["decision.reachability_grid_points"],
        "training_draws": parameters["model.training_draws"],
        "parameter_draws": parameters["model.parameter_draws"],
        "input_draws": parameters["model.input_draws"],
        "input_noise_fraction": parameters["model.input_noise_fraction"],
        "protection_calibration": {
            "confidence_level": parameters["model.protection_confidence_level"],
            "bootstrap_samples": parameters["model.protection_bootstrap_samples"],
            "resampling_unit": "physical_unit",
            "quantile_method": parameters["model.protection_quantile_method"],
            "noninferiority_margin": parameters["evidence.maximum_seed_delta"],
        },
        "domain_candidate_sets": {
            domain: list(domain_candidate_models(domain, parameters)) for domain in CORE_DOMAINS
        },
        "outer_training_calibration_fraction": parameters["model.outer_training_calibration_fraction"],
        "quality_failure_action": parameters["model.quality_failure_action"],
        "outer_folds": parameters["model.outer_folds"],
        "epochs": parameters["model.epochs"],
        "seed": seed,
        "device": device,
        "parameter_registry_sha256": registry.digest,
        "auxiliary_draw_caps": {
            "training_draws": parameters["model.aux_training_draws"],
            "parameter_draws": parameters["model.aux_parameter_draws"],
            "input_draws": parameters["model.aux_input_draws"],
            "scope": list(parameters["model.auxiliary_domains"]),
        },
    }
    config["reachable_actions_on_unit_probability_grid"] = validate_policy_reachability(config)
    draw_counts = (
        parameters["model.training_draws"],
        parameters["model.parameter_draws"],
        parameters["model.input_draws"],
        parameters["model.aux_training_draws"],
        parameters["model.aux_parameter_draws"],
        parameters["model.aux_input_draws"],
    )
    if any(value < 1 for value in draw_counts):
        raise ValueError("all posterior draw counts must be positive")
    all_draws = []
    all_summaries = []
    traces = {}
    auxiliary_role_status = {}
    input_hashes = {}
    domains, processing_manifest = model_domains_from_manifest(input_root, parameters)
    if processing_manifest.get("parameter_registry_sha256") != registry.digest:
        raise ValueError("processing and model parameter-registry hashes disagree")
    input_hashes["PROCESSING_MANIFEST.json"] = sha256(input_root / "PROCESSING_MANIFEST.json")
    for domain in domains:
        path = input_root / f"{domain}_features.csv"
        frame = pd.read_csv(path)
        input_hashes[path.name] = sha256(path)
        if domain in parameters["model.auxiliary_domains"]:
            eligibility = assess_auxiliary_binary_eligibility(frame, parameters, domain)
            auxiliary_role_status[domain] = eligibility
            if eligibility["eligibility"] != "ELIGIBLE_FOR_AUXILIARY_BINARY_PROTECTION":
                # Preserve the processed auxiliary table and its declared
                # transport/heterogeneity role, but keep it out of the binary
                # policy path so an ineligible auxiliary table cannot block
                # the core domains.
                traces[domain] = {
                    "domain": domain,
                    "role": "auxiliary_transport_or_heterogeneity_only",
                    "binary_protection": eligibility,
                    "physical_unit_key": "unit_id",
                }
                continue
        if domain in parameters["model.auxiliary_domains"]:
            training_draws = min(
                parameters["model.training_draws"], parameters["model.aux_training_draws"]
            )
            parameter_draws = min(
                parameters["model.parameter_draws"], parameters["model.aux_parameter_draws"]
            )
            input_draws = min(
                parameters["model.input_draws"], parameters["model.aux_input_draws"]
            )
        else:
            training_draws = parameters["model.training_draws"]
            parameter_draws = parameters["model.parameter_draws"]
            input_draws = parameters["model.input_draws"]
        summaries, draws, trace = posterior_oof(
            frame=frame,
            domain=domain,
            training_draws=training_draws,
            parameter_draws=parameter_draws,
            input_draws=input_draws,
            input_noise_fraction=parameters["model.input_noise_fraction"],
            epochs=parameters["model.epochs"],
            folds=parameters["model.outer_folds"],
            seed=seed + stable_seed(domain),
            device=device,
            parameters=parameters,
            registered_model_seed=seed,
        )
        all_draws.append(draws)
        all_summaries.append(summaries)
        traces[domain] = trace
    draws = pd.concat(all_draws, ignore_index=True)
    pmfs = pd.concat(all_summaries, ignore_index=True)
    policy_rows = attach_policy(draws, config)
    policy_report = summarize_policy(policy_rows)
    draws.to_csv(output_root / "posterior_draws.csv", index=False)
    pmfs.to_csv(output_root / "posterior_predictive_pmfs.csv", index=False)
    policy_rows.to_csv(output_root / "policy_rows.csv", index=False)
    (output_root / "FROZEN_MODEL_CONFIG.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = {
        "development_id": "FARC-R5-INTEGRATED-DEVELOPMENT",
        "track": "EXPLORATORY",
        "input_hashes": input_hashes,
        "processing_id": processing_manifest.get("processing_id"),
        "model_code_sha256": sha256(Path(__file__)),
        "parameter_registry_sha256": registry.digest,
        "resolved_parameters": parameters,
        "config": config,
        "actual_role_trace": traces,
        "auxiliary_role_status": auxiliary_role_status,
        "auxiliary_exclusion_contract": {
            "ineligible_status": "UNRESOLVED",
            "ineligible_code": "INELIGIBLE_FOR_BINARY_PROTECTION",
            "core_gate_authority": False,
            "policy_rows_emitted": False,
        },
        "policy": policy_report,
        "zero_marginal_acquisition_cost_effects": break_even_acquisition_costs(policy_rows),
        "ablation_results": ablation_summary(draws),
        "uncertainty_contract": {
            "posterior_predictive": "weighted integral over training, model, parameter, and new-input draws",
            "class_assignment": "full binary PMF retained and propagated to all action losses",
            "pmf_only_summary_is_sufficient": False,
            "new_input_uncertainty_boundary": "exploratory sensitivity distribution; physical calibration remains unresolved",
        },
        "ablation_contract": list(parameters["model.names"]),
        "protected_policy_models": "one selected candidate per outer fold, compared with anchor only",
        "status": "VERIFIED_WITHIN_SCOPE",
    }
    (output_root / "DEVELOPMENT_REPORT.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--parameters", default=str(DEFAULT_PARAMETERS))
    return parser.parse_args()


def main() -> None:
    report = run(parse_args())
    print(json.dumps({"status": report["status"], "device": report["config"]["device"]}, sort_keys=True))


if __name__ == "__main__":
    main()
