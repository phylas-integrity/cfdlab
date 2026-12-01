"""Benchmark runner over registry rows' smoke cases, with wall-clock timing and provenance JSON.

Discretization: whatever each row's ``smoke_case`` defines; the runner only advances it with
``cfdlab.testing.invariants.run_case`` (one compiled program per model structure). Design order: not applicable.
AD modes: not differentiated. Claimed invariants: each record states whether the final state is finite and the
wall time excludes compilation (one untimed warm-up run, then one timed run, both blocked until ready).
Known limitations: single timed repetition; times are indicative, never asserted against a threshold.
"""

import pathlib
import re
import time
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp

from cfdlab.benchmarks import provenance
from cfdlab.core.interfaces import SolverEntry
from cfdlab.testing.invariants import run_case

__all__ = ["run_all", "run_and_write", "run_entry"]


def _leaves(tree: Any) -> list[Any]:
    return [x for x in jax.tree.leaves(tree) if hasattr(x, "dtype")]


def run_entry(entry: SolverEntry) -> dict[str, Any]:
    """Run ``entry.smoke_case()`` once (after a warm-up) and return its provenance record.

    Parameters
    ----------
    entry : SolverEntry
        Registry row.

    Returns
    -------
    dict
        ``key``, ``family``, ``equations``, ``dtype``, ``n_steps``, ``dt``, ``wall_time_s``, ``finite`` plus the
        run-independent fields of ``cfdlab.benchmarks.provenance.collect``.
    """
    case = entry.smoke_case()
    jax.block_until_ready(run_case(case))  # warm-up: compile
    t0 = time.perf_counter()
    final = jax.block_until_ready(run_case(case))
    wall = time.perf_counter() - t0
    leaves = _leaves(final)
    finite = all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)
    dtype = str(jnp.result_type(*leaves)) if leaves else "none"
    m = entry.metadata
    return {
        "key": m.key,
        "family": m.family,
        "equations": m.equations,
        "dtype": dtype,
        "n_steps": int(case.n_steps),
        "dt": float(case.dt),
        "wall_time_s": wall,
        "finite": finite,
        **provenance.collect(),
    }


def _filename(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", key) + ".json"


def run_and_write(entry: SolverEntry, out_dir: pathlib.Path) -> pathlib.Path:
    """Run one row and write ``<out_dir>/<key>.json``.

    Parameters
    ----------
    entry : SolverEntry
        Registry row.
    out_dir : pathlib.Path
        Output directory; created if missing.

    Returns
    -------
    pathlib.Path
        Path of the JSON record.
    """
    return provenance.write_json(out_dir / _filename(entry.metadata.key), run_entry(entry))


def run_all(entries: Sequence[SolverEntry], out_dir: pathlib.Path) -> list[pathlib.Path]:
    """Run every row, write one JSON per row and an ``index.json`` summarizing the run.

    Parameters
    ----------
    entries : sequence of SolverEntry
        Rows to run, in order.
    out_dir : pathlib.Path
        Output directory.

    Returns
    -------
    list of pathlib.Path
        Per-row record paths in input order.

    Raises
    ------
    ValueError
        If two rows share a key (their records would overwrite each other).
    """
    keys = [e.metadata.key for e in entries]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate registry keys: {sorted({k for k in keys if keys.count(k) > 1})}")
    paths: list[pathlib.Path] = []
    cases: list[dict[str, Any]] = []
    for e in entries:
        p = run_and_write(e, out_dir)
        paths.append(p)
        cases.append({"key": e.metadata.key, "file": p.name})
    provenance.write_json(out_dir / "index.json", {"provenance": provenance.collect(), "cases": cases})
    return paths
