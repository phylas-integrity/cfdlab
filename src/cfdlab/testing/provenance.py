"""Reference values with provenance. reference() raises unless the entry is VERIFIED."""

from __future__ import annotations

import functools
import hashlib
import math
import pathlib
import tomllib
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

PKG = pathlib.Path(__file__).resolve().parents[1]
REGISTRY = PKG / "references" / "registry.toml"


class UnverifiedReference(LookupError):
    """Raised for missing, UNVERIFIED, CONFLICT or incomplete entries."""


@dataclass(frozen=True)
class Reference:
    """A VERIFIED registry entry: value (scalar or table), band, units and its primary-source provenance."""

    key: str
    value: float | NDArray[np.float64]
    band: float
    band_kind: str
    units: str
    source: str
    locator: str
    quote: str


@functools.cache
def _load() -> dict[str, Any]:
    return tomllib.loads(REGISTRY.read_text(encoding="utf-8"))


def reference(key: str) -> Reference:
    """Return the registry entry ``key`` (dotted path); raise UnverifiedReference unless it is VERIFIED."""
    node: dict[str, Any] = _load()
    try:
        for part in key.split("."):
            node = cast(dict[str, Any], node[part])
    except KeyError as exc:
        raise UnverifiedReference(f"{key}: not in registry") from exc
    status = node.get("status", "UNVERIFIED")
    if status != "VERIFIED" or not node.get("quote") or not node.get("locator"):
        raise UnverifiedReference(
            f"{key}: status={status}; verify against {node.get('source', '?')} ({node.get('locator', '?')})"
        )
    if "data" in node:
        path = PKG / "references" / node["data"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != node.get("sha256"):
            raise UnverifiedReference(f"{key}: data sha256 mismatch")
        value = np.loadtxt(path, delimiter=",", comments="#")
    else:
        value = float(node["value"])
        if math.isnan(value):
            raise UnverifiedReference(f"{key}: value is nan")
    return Reference(
        key,
        value,
        float(node.get("band", 0.0)),
        node.get("band_kind", "published"),
        node.get("units", ""),
        node["source"],
        node["locator"],
        node["quote"],
    )
