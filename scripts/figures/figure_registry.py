#!/usr/bin/env python3
"""Canonical manuscript figure numbering and semantic identity registry."""
from __future__ import annotations

from dataclasses import dataclass
from string import ascii_lowercase


@dataclass(frozen=True)
class FigureSpec:
    number: int
    key: str
    stem: str
    panels: int
    caption_anchor: str


FIGURE_REGISTRY = (
    FigureSpec(1, "workflow", "figure_01_workflow", 1, "Domain-adaptive prediction modules"),
    FigureSpec(2, "information_frontier", "figure_02_information_frontier", 2, "Controlled certifiable retention"),
    FigureSpec(3, "power_planning", "figure_03_power_planning", 2, "Exact certification probability"),
    FigureSpec(4, "false_authorization", "figure_04_false_authorization", 2, "False authorization"),
    FigureSpec(5, "hairlab", "figure_05_hairlab", 2, "HAIRLAB absolute forecast errors"),
    FigureSpec(6, "verified_extensions", "figure_06_verified_extensions", 3, "Independent audit extensions"),
    FigureSpec(7, "rh20t", "figure_07_rh20t", 2, "RH20T interval width"),
)

FIGURE_BY_KEY = {spec.key: spec for spec in FIGURE_REGISTRY}
FIGURE_KEYS = tuple(spec.key for spec in FIGURE_REGISTRY)
FIGURE_STEMS = tuple(spec.stem for spec in FIGURE_REGISTRY)


def validate_registry() -> None:
    expected_numbers = tuple(range(1, len(FIGURE_REGISTRY) + 1))
    numbers = tuple(spec.number for spec in FIGURE_REGISTRY)
    if numbers != expected_numbers:
        raise RuntimeError(f"figure registry numbers are not sequential: {numbers}")
    if len(FIGURE_BY_KEY) != len(FIGURE_REGISTRY) or len(set(FIGURE_STEMS)) != len(FIGURE_REGISTRY):
        raise RuntimeError("figure registry keys and stems must be unique")
    for spec in FIGURE_REGISTRY:
        expected_prefix = f"figure_{spec.number:02d}_"
        if not spec.stem.startswith(expected_prefix):
            raise RuntimeError(f"{spec.key} stem does not encode Figure {spec.number}: {spec.stem}")
        if not 1 <= spec.panels <= len(ascii_lowercase):
            raise RuntimeError(f"invalid panel count for Figure {spec.number}: {spec.panels}")


def figure_spec(key: str) -> FigureSpec:
    try:
        return FIGURE_BY_KEY[key]
    except KeyError as error:
        raise RuntimeError(f"unknown manuscript figure key: {key}") from error


def validate_panel_titles(key: str, titles: list[str]) -> None:
    spec = figure_spec(key)
    if len(titles) != spec.panels:
        raise RuntimeError(
            f"Figure {spec.number} ({spec.key}) has {len(titles)} panels; expected {spec.panels}"
        )
    if spec.panels == 1:
        return
    expected = tuple(f"({ascii_lowercase[index]})" for index in range(spec.panels))
    observed = tuple(title.strip()[:3] for title in titles)
    if observed != expected:
        raise RuntimeError(
            f"Figure {spec.number} panel labels are {observed}; expected {expected}"
        )


validate_registry()
