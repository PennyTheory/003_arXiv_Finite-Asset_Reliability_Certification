from __future__ import annotations

from pathlib import Path


def repository_root() -> Path:
    """Return the root of this source checkout."""
    return Path(__file__).resolve().parents[2]
