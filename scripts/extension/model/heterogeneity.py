#!/usr/bin/env python3
"""Bayesian marginal random-effects sensitivity with full tau propagation."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from farc_r5.paths import repository_root

import numpy as np
import pandas as pd
from scipy.special import logsumexp


HERE = Path(__file__).resolve().parent
EXTENSION_ROOT = repository_root() / "scripts" / "extension"
PARAMETER_CODE = EXTENSION_ROOT / "parameters" / "load_parameters.py"


def load_parameter_module():
    spec = importlib.util.spec_from_file_location("integrated_parameter_registry_heterogeneity", PARAMETER_CODE)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError(f"cannot load {PARAMETER_CODE}")
    sys.modules["integrated_parameter_registry_heterogeneity"] = module
    spec.loader.exec_module(module)
    return module


PARAMETERS = load_parameter_module()
DEFAULT_PARAMETERS = PARAMETERS.DEFAULT_REGISTRY
DEFAULT_HETEROGENEITY_PARAMETERS = PARAMETERS.load_registry().for_consumer("heterogeneity")


def _components(estimates: np.ndarray, standard_errors: np.ndarray, tau: np.ndarray):
    variance = np.square(standard_errors)[None, :] + np.square(tau)[:, None]
    precision = 1.0 / variance
    total_precision = precision.sum(axis=1)
    mean = (precision * estimates[None, :]).sum(axis=1) / total_precision
    residual = (precision * np.square(estimates[None, :] - mean[:, None])).sum(axis=1)
    return variance, precision, total_precision, mean, residual


def log_tau_posterior(
    estimates: np.ndarray,
    standard_errors: np.ndarray,
    tau: np.ndarray,
    generator: str,
    degrees_freedom: int | None = None,
) -> np.ndarray:
    if degrees_freedom is None:
        degrees_freedom = DEFAULT_HETEROGENEITY_PARAMETERS["heterogeneity.student_degrees_freedom"]
    estimates = np.asarray(estimates, dtype=float)
    standard_errors = np.asarray(standard_errors, dtype=float)
    tau = np.asarray(tau, dtype=float)
    if estimates.ndim != 1 or estimates.shape != standard_errors.shape or len(estimates) < 3:
        raise ValueError("at least three aligned domain estimates are required")
    if not np.isfinite(estimates).all() or not np.isfinite(standard_errors).all() or np.any(standard_errors <= 0):
        raise ValueError("estimates and positive standard errors must be finite")
    if np.any(tau <= 0):
        raise ValueError("tau grid must be strictly positive")
    variance, precision, total_precision, _, residual = _components(estimates, standard_errors, tau)
    trace_one = precision.sum(axis=1)
    trace_two = np.square(precision).sum(axis=1)
    n = len(estimates)
    if generator == "normal":
        log_prior = np.log(tau) + 0.5 * np.log(total_precision) + 0.5 * np.log(trace_two)
        log_kernel = -0.5 * np.log(variance).sum(axis=1) - 0.5 * np.log(total_precision) - 0.5 * residual
    elif generator == "student_t3":
        d = degrees_freedom
        information = (2.0 * (n + d) * trace_two - 2.0 * np.square(trace_one)) / (n + d + 2.0)
        if np.any(information <= 0):
            raise ValueError("Student-t Jeffreys information is nonpositive")
        log_prior = np.log(tau) + 0.5 * np.log(total_precision) + 0.5 * np.log(information)
        log_kernel = (
            -0.5 * np.log(variance).sum(axis=1)
            - 0.5 * np.log(total_precision)
            - 0.5 * (n + d - 1.0) * np.log1p(residual / d)
        )
    else:
        raise ValueError(f"unknown generator: {generator}")
    return log_prior + log_kernel


def posterior_grid(
    estimates: np.ndarray,
    standard_errors: np.ndarray,
    generator: str,
    grid_size: int | None = None,
    parameters: dict | None = None,
) -> dict[str, np.ndarray]:
    if parameters is None:
        parameters = DEFAULT_HETEROGENEITY_PARAMETERS
    if grid_size is None:
        grid_size = parameters["heterogeneity.grid_size"]
    degrees_freedom = parameters["heterogeneity.student_degrees_freedom"]
    scale = max(
        float(np.ptp(estimates)),
        float(np.max(standard_errors)),
        parameters["heterogeneity.minimum_scale"],
    )
    tau = np.geomspace(
        scale * parameters["heterogeneity.tau_lower_scale"],
        scale * parameters["heterogeneity.tau_upper_scale"],
        grid_size,
    )
    log_density = log_tau_posterior(
        estimates, standard_errors, tau, generator, degrees_freedom
    )
    delta = np.gradient(tau)
    log_mass = log_density + np.log(delta)
    mass = np.exp(log_mass - logsumexp(log_mass))
    variance, precision, total_precision, conditional_mean, residual = _components(
        estimates, standard_errors, tau
    )
    if generator == "normal":
        conditional_scale = np.sqrt(1.0 / total_precision)
    else:
        d = float(degrees_freedom)
        conditional_scale = np.sqrt(
            (d + residual) / (d + len(estimates) - 1.0) / total_precision
        )
    return {
        "tau": tau,
        "mass": mass,
        "conditional_mean": conditional_mean,
        "conditional_scale": conditional_scale,
        "variance": variance,
        "precision": precision,
    }


def weighted_quantile(values: np.ndarray, weights: np.ndarray, probability: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(np.interp(probability, cumulative, values[order]))


def summarize_posterior(
    estimates: np.ndarray,
    standard_errors: np.ndarray,
    generator: str,
    seed: int | None = None,
    samples: int | None = None,
    parameters: dict | None = None,
) -> dict:
    if parameters is None:
        parameters = DEFAULT_HETEROGENEITY_PARAMETERS
    if seed is None:
        seed = parameters["heterogeneity.seed"]
    if samples is None:
        samples = parameters["heterogeneity.samples"]
    grid = posterior_grid(estimates, standard_errors, generator, parameters=parameters)
    rng = np.random.default_rng(seed)
    index = rng.choice(len(grid["tau"]), size=samples, replace=True, p=grid["mass"])
    tau_draw = grid["tau"][index]
    mean = grid["conditional_mean"][index]
    scale = grid["conditional_scale"][index]
    if generator == "normal":
        mu_draw = mean + scale * rng.normal(size=samples)
    else:
        degrees_freedom = parameters["heterogeneity.student_degrees_freedom"]
        mu_draw = mean + scale * rng.standard_t(
            df=len(estimates) + degrees_freedom - 1, size=samples
        )
    tau_mass = grid["mass"]
    return {
        "generator": generator,
        "prior": "Jeffreys prior for the selected marginal generator",
        "tau": {
            "mean": float(np.sum(grid["tau"] * tau_mass)),
            "median": weighted_quantile(grid["tau"], tau_mass, 0.5),
            "credible_interval_95": [
                weighted_quantile(grid["tau"], tau_mass, 0.025),
                weighted_quantile(grid["tau"], tau_mass, 0.975),
            ],
        },
        "mu": {
            "mean": float(mu_draw.mean()),
            "median": float(np.median(mu_draw)),
            "credible_interval_95": [float(np.quantile(mu_draw, 0.025)), float(np.quantile(mu_draw, 0.975))],
            "probability_below_zero": float(np.mean(mu_draw < 0.0)),
        },
        "posterior_samples": samples,
    }


def domain_effects(
    policy_rows: pd.DataFrame,
    core_domains: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    if core_domains is None:
        core_domains = DEFAULT_HETEROGENEITY_PARAMETERS["model.core_domains"]
    policy_rows = policy_rows.loc[
        policy_rows["policy"].isin(["anchor", "protected_enhanced"])
        & policy_rows["domain"].isin(core_domains)
    ].copy()
    unit = (
        policy_rows.groupby(["domain", "unit_id", "policy"], sort=True)["realized_loss"]
        .mean()
        .unstack("policy")
    )
    if set(unit.columns) != {"anchor", "protected_enhanced"}:
        raise ValueError("paired anchor/protected unit losses are required")
    unit["difference"] = unit["protected_enhanced"] - unit["anchor"]
    rows = []
    for domain, part in unit.groupby(level="domain"):
        values = part["difference"].to_numpy(dtype=float)
        if len(values) < 3:
            raise ValueError(f"{domain}: at least three physical units are required")
        rows.append(
            {
                "domain": domain,
                "estimate": float(values.mean()),
                "standard_error": float(values.std(ddof=1) / np.sqrt(len(values))),
                "physical_units": int(len(values)),
            }
        )
    return pd.DataFrame(rows).sort_values("domain").reset_index(drop=True)


def analyze(policy_rows: pd.DataFrame, parameter_path: str | Path = DEFAULT_PARAMETERS) -> dict:
    registry = PARAMETERS.load_registry(parameter_path)
    parameters = registry.for_consumer("heterogeneity")
    effects = domain_effects(policy_rows, parameters["model.core_domains"])
    estimates = effects["estimate"].to_numpy(float)
    standard_errors = effects["standard_error"].to_numpy(float)
    if np.any(standard_errors <= 0):
        return {
            "analysis_id": "FARC-R5-BAYESIAN-HETEROGENEITY",
            "parameter_registry_sha256": registry.digest,
            "resolved_parameters": parameters,
            "domain_effects": effects.to_dict(orient="records"),
            "sensitivity": [],
            "no_pooled_rescue": True,
            "domain_decision_rule": "each domain decision remains separate; no pooled estimate is emitted",
            "status": "UNRESOLVED",
            "reason": "at least one discrete unit-level loss contrast has zero estimated standard error",
            "reopen_trigger": "a nondegenerate loss contrast or a prespecified likelihood for tied discrete contrasts",
        }
    sensitivity = [
        summarize_posterior(
            estimates,
            standard_errors,
            generator,
            parameters["heterogeneity.seed"] + index,
            parameters["heterogeneity.samples"],
            parameters,
        )
        for index, generator in enumerate(parameters["heterogeneity.generators"])
    ]
    return {
        "analysis_id": "FARC-R5-BAYESIAN-HETEROGENEITY",
        "parameter_registry_sha256": registry.digest,
        "resolved_parameters": parameters,
        "model": "x_i = mu + lambda_i + epsilon_i; marginal covariance diag(s_i^2 + tau^2)",
        "domain_effects": effects.to_dict(orient="records"),
        "sensitivity": sensitivity,
        "no_pooled_rescue": True,
        "domain_decision_rule": "each domain decision remains separate; mu and tau are secondary characterization only",
        "status": "VERIFIED_WITHIN_SCOPE",
        "residual_risk": "three domains weakly identify tau",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-rows", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--parameters", default=str(DEFAULT_PARAMETERS))
    args = parser.parse_args()
    result = analyze(pd.read_csv(args.policy_rows), args.parameters)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "domains": len(result["domain_effects"])}, sort_keys=True))


if __name__ == "__main__":
    main()
