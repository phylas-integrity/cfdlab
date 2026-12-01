"""Provenance records for benchmark runs: git sha, library versions, platform, dtype and wall time.

Discretization: not applicable (bookkeeping). Design order: not applicable. AD modes: not differentiable.
Claimed invariants: the record is plain JSON (``json.dumps`` round-trips it). Known limitations: the git sha is
that of the working directory's checkout and is ``"unknown"`` outside a git work tree (an installed wheel).
"""

import json
import pathlib
import platform
import subprocess
from importlib import metadata
from typing import Any

import jax

__all__ = ["collect", "git_sha", "write_json"]

_PACKAGES = ("jax", "jaxlib", "equinox", "lineax", "optimistix", "numpy", "scipy", "cfdlab")


def git_sha(cwd: pathlib.Path | None = None) -> str:
    """Return the HEAD commit sha of the checkout containing ``cwd`` (default: this package), or ``"unknown"``.

    Parameters
    ----------
    cwd : pathlib.Path, optional
        Directory inside the work tree; defaults to the directory of this module.

    Returns
    -------
    str
        40-hex sha, with a ``-dirty`` suffix when tracked files are modified; ``"unknown"`` without git.
    """
    where = str(cwd or pathlib.Path(__file__).resolve().parent)
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=where, capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=where,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def collect() -> dict[str, Any]:
    """Return the run-independent provenance: git sha, library versions and platform.

    Returns
    -------
    dict
        Keys ``git_sha``, ``versions`` (python plus the installed core libraries) and ``platform``.
    """
    versions: dict[str, str] = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return {
        "git_sha": git_sha(),
        "versions": versions,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "jax_backend": jax.default_backend(),
            "jax_devices": [str(d) for d in jax.devices()],
        },
    }


def write_json(path: pathlib.Path, record: dict[str, Any]) -> pathlib.Path:
    """Write ``record`` as sorted, indented UTF-8 JSON and return ``path``.

    Parameters
    ----------
    path : pathlib.Path
        Destination file; the parent directory is created.
    record : dict
        JSON-serializable record.

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
