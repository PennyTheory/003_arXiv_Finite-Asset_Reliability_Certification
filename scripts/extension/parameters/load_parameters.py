#!/usr/bin/env python3
"""Validate and resolve the sole active project parameter registry."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from farc_r5.paths import repository_root
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_REGISTRY = repository_root() / "configs" / "integrated_PARAMETERS.json"
ROOT_FIELDS = {"registry_id", "schema_version", "parameters", "consumers"}
ENTRY_FIELDS = {"value", "type", "unit", "scope", "classification", "source"}
OPTIONAL_ENTRY_FIELDS = {"range", "choices"}
PARAMETER_TYPES = {"integer", "number", "string", "integer_list", "string_list"}
CLASSIFICATIONS = {"scientific", "operational", "diagnostic"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches_type(value: Any, declared: str) -> bool:
    if declared == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if declared == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if declared == "string":
        return isinstance(value, str)
    if declared == "integer_list":
        return isinstance(value, list) and bool(value) and all(
            isinstance(item, int) and not isinstance(item, bool) for item in value
        )
    if declared == "string_list":
        return isinstance(value, list) and bool(value) and all(isinstance(item, str) for item in value)
    return False


def _validate_entry(name: str, entry: Any) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"{name}: parameter entry must be an object")
    fields = set(entry)
    missing = ENTRY_FIELDS - fields
    unknown = fields - ENTRY_FIELDS - OPTIONAL_ENTRY_FIELDS
    if missing or unknown:
        raise ValueError(f"{name}: missing fields {sorted(missing)} or unknown fields {sorted(unknown)}")
    declared = entry["type"]
    if declared not in PARAMETER_TYPES or not _matches_type(entry["value"], declared):
        raise ValueError(f"{name}: value does not match declared type {declared!r}")
    if entry["classification"] not in CLASSIFICATIONS:
        raise ValueError(f"{name}: invalid classification")
    for field in ("unit", "scope", "source"):
        if not isinstance(entry[field], str) or not entry[field].strip():
            raise ValueError(f"{name}: {field} must be a nonempty string")
    if "range" in entry:
        bounds = entry["range"]
        if (
            declared not in {"integer", "number"}
            or not isinstance(bounds, list)
            or len(bounds) != 2
            or any(bound is not None and not isinstance(bound, (int, float)) for bound in bounds)
        ):
            raise ValueError(f"{name}: range must be a two-element numeric bound")
        lower, upper = bounds
        value = entry["value"]
        if lower is not None and value < lower or upper is not None and value > upper:
            raise ValueError(f"{name}: value is outside its legal range")
    if "choices" in entry:
        choices = entry["choices"]
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"{name}: choices must be a nonempty list")
        values = entry["value"] if declared.endswith("_list") else [entry["value"]]
        if any(value not in choices for value in values):
            raise ValueError(f"{name}: value is outside its legal choices")


@dataclass(frozen=True)
class ParameterRegistry:
    path: Path
    digest: str
    entries: dict[str, dict[str, Any]]
    consumers: dict[str, tuple[str, ...]]

    def value(self, name: str) -> Any:
        if name not in self.entries:
            raise KeyError(f"unregistered parameter: {name}")
        return self.entries[name]["value"]

    def for_consumer(self, consumer: str) -> dict[str, Any]:
        if consumer not in self.consumers:
            raise KeyError(f"unregistered parameter consumer: {consumer}")
        return {name: self.value(name) for name in self.consumers[consumer]}

    def snapshot(self) -> dict[str, Any]:
        return {name: entry["value"] for name, entry in sorted(self.entries.items())}


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> ParameterRegistry:
    registry_path = Path(path).resolve()
    raw = json.loads(registry_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != ROOT_FIELDS:
        raise ValueError("parameter registry root fields differ from the active schema")
    if raw["schema_version"] != 1 or not isinstance(raw["registry_id"], str):
        raise ValueError("parameter registry identity or schema version is invalid")
    entries = raw["parameters"]
    consumers = raw["consumers"]
    if not isinstance(entries, dict) or not entries or not isinstance(consumers, dict) or not consumers:
        raise ValueError("parameter registry requires nonempty parameters and consumers")
    for name, entry in entries.items():
        _validate_entry(name, entry)
    assigned: set[str] = set()
    resolved_consumers: dict[str, tuple[str, ...]] = {}
    for consumer, names in consumers.items():
        if not isinstance(consumer, str) or not isinstance(names, list) or not names or len(names) != len(set(names)):
            raise ValueError("parameter consumer contracts must be named, nonempty, and duplicate-free")
        unknown = set(names) - set(entries)
        if unknown:
            raise ValueError(f"{consumer}: unknown registered parameter names {sorted(unknown)}")
        assigned.update(names)
        resolved_consumers[consumer] = tuple(names)
    unassigned = set(entries) - assigned
    if unassigned:
        raise ValueError(f"parameter registry contains unconsumed entries: {sorted(unassigned)}")
    return ParameterRegistry(registry_path, sha256(registry_path), entries, resolved_consumers)
