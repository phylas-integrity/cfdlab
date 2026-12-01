# why: third-party typing gap (jax.numpy signatures are partially Unknown), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Precision report: absolute errors of every exported model against its float64 reference (P15-C04).

Discretization: none. For one registry row and one backend (``jax.export`` round trip, IREE, LiteRT) the record
holds ``abs_error = max |u_artifact - u_float64|`` after ``n_steps`` steps, the reference scale ``max |u_float64|``,
the float32 round-off bound ``tol = 10 gamma_n(float32) scale`` (``cfdlab.testing.tolerances.roundoff_atol``,
``n = n_steps * ops_per_step``) and ``ok = abs_error <= tol``. ``write_report`` appends the records as JSON lines
so the absolute magnitudes survive the run (``artifacts/precision_report.jsonl`` by default, ``CFDLAB_PRECISION``
overrides).

AD modes: not applicable. Invariants: none. Limitations: one smoke case per row; a backend that cannot lower a row
raises, it is never recorded as an error of zero.
"""

import dataclasses
import json
import os
import pathlib
from collections.abc import Callable, Iterable
from typing import Any

import jax.numpy as jnp
import numpy as np

from cfdlab.core.interfaces import SolverEntry
from cfdlab.deploy.export import deserialize, export_step_map, serialize, step_map
from cfdlab.deploy.smoke import Runner, absolute_errors, reference_float64
from cfdlab.testing.tolerances import roundoff_atol

__all__ = ["BACKENDS", "PrecisionRecord", "build_report", "precision_record", "write_report"]


@dataclasses.dataclass(frozen=True, slots=True)
class PrecisionRecord:
    """Final. Absolute error of one exported model on one backend against its float64 reference.

    Parameters
    ----------
    key : str
        Registry key.
    backend : str
        ``"jax_export"``, ``"iree"`` or ``"litert"``.
    dtype : str
        Policy dtype of the artifact.
    abs_error : float
        ``max |u_artifact - u_float64|`` over all state leaves.
    ref_abs : float
        ``max |u_float64|``.
    tol : float
        Float32 round-off bound for ``n_ops`` operations at scale ``ref_abs``.
    n_ops : int
        ``n_steps * ops_per_step``.
    ok : bool
        ``abs_error <= tol``.
    """

    key: str
    backend: str
    dtype: str
    abs_error: float
    ref_abs: float
    tol: float
    n_ops: int
    ok: bool


def _jax_export_runner(entry: SolverEntry) -> Runner:
    sm = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)
    restored = deserialize(serialize(export_step_map(sm)))
    return lambda *a: tuple(np.asarray(o) for o in restored.call(*a))


def _iree_runner(entry: SolverEntry) -> Runner:
    import functools

    from cfdlab.deploy.iree_backend import compile_iree, run_iree

    sm = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)
    return functools.partial(run_iree, compile_iree(export_step_map(sm)))


def _litert_runner(entry: SolverEntry) -> Runner:
    import functools

    from cfdlab.deploy.litert_backend import convert_litert, run_litert

    sm = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)
    return functools.partial(run_litert, convert_litert(sm.fn, sm.specs()))


BACKENDS: dict[str, Callable[[SolverEntry], Runner]] = {
    "jax_export": _jax_export_runner,
    "iree": _iree_runner,
    "litert": _litert_runner,
}


def precision_record(entry: SolverEntry, backend: str, runner: Runner) -> PrecisionRecord:
    """Measure one artifact against the float64 reference of its row.

    Parameters
    ----------
    entry : SolverEntry
        Registry row.
    backend : str
        Backend name for the record.
    runner : callable
        Deployed float32 artifact.

    Returns
    -------
    PrecisionRecord
        Absolute error, scale, bound and verdict.
    """
    sm32 = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)
    _, ref = reference_float64(entry)
    err, scale, n_ops = absolute_errors(sm32, runner, ref)
    tol = roundoff_atol(n_ops, scale, np.float32)
    return PrecisionRecord(entry.metadata.key, backend, "float32", err, scale, tol, n_ops, bool(err <= tol))


def build_report(entries: Iterable[SolverEntry], backends: Iterable[str] = tuple(BACKENDS)) -> list[PrecisionRecord]:
    """Build the precision records of every ``(entry, backend)`` pair.

    Parameters
    ----------
    entries : iterable of SolverEntry
        Rows to export.
    backends : iterable of str, optional
        Keys of ``BACKENDS``; defaults to all three.

    Returns
    -------
    list of PrecisionRecord
        One record per pair, entries outermost.
    """
    names = tuple(backends)
    return [precision_record(e, b, BACKENDS[b](e)) for e in entries for b in names]


def write_report(records: Iterable[PrecisionRecord], path: str | os.PathLike[str] | None = None) -> pathlib.Path:
    """Write the records as JSON lines (replacing any earlier report at ``path``) and return the path.

    Parameters
    ----------
    records : iterable of PrecisionRecord
        Records to write.
    path : path-like, optional
        Destination; defaults to ``$CFDLAB_PRECISION`` or ``artifacts/precision_report.jsonl``.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    out = pathlib.Path(
        path if path is not None else os.environ.get("CFDLAB_PRECISION", "artifacts/precision_report.jsonl")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = [dataclasses.asdict(r) for r in records]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return out
