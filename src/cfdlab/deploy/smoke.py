# why: third-party typing gap (jax.numpy and jax.tree signatures are partially Unknown), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Smoke tests of a deployed artifact against the float64 reference (P15-C02, P15-C03, P15-C04).

Discretization: none. A deployed artifact is any callable ``runner(*leaves) -> leaves`` on NumPy arrays (an IREE
module, a LiteRT interpreter, a deserialized ``jax.export`` artifact). ``verification_smoke`` compares the runner's
final state at the float32 policy with the float64 step map of the same row; ``invariant_smoke`` re-checks the
state-only invariants a row claims (``conservation``, ``steady_state``, ``translation``) with the runner doing the
stepping. Every tolerance is ``cfdlab.testing.tolerances`` at ``dtype=float32`` with ``n_ops = n_steps *
ops_per_step`` (Higham 2002, Lemma 3.1), the same count the float64 invariant tests use.

AD modes: not applicable. Invariants checked: those named above; the others in ``CATALOG`` need a second model run
(``dt_independence``, ``galilean``) or model protocols (``positivity``, ``entropy``) and stay with the float64
tests. Limitations: one smoke case per row; the artifact has a fixed shape, so the checks cannot change resolution.
"""

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np

from cfdlab.core.interfaces import SolverEntry
from cfdlab.deploy.export import StepMap, step_map
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

__all__ = [
    "SMOKE_INVARIANTS",
    "Runner",
    "absolute_errors",
    "invariant_smoke",
    "reference_float64",
    "verification_smoke",
]

Runner = Callable[..., tuple[Any, ...]]

SMOKE_INVARIANTS: tuple[str, ...] = ("conservation", "steady_state", "translation")


def _n_ops(sm: StepMap) -> int:
    return sm.case.n_steps * sm.case.model.ops_per_step()


def _maxdiff(a: Any, b: Any) -> float:
    return max(
        (
            float(np.max(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64))))
            for x, y in zip(a, b, strict=True)
        ),
        default=0.0,
    )


def _maxabs(a: Any) -> float:
    return max((float(np.max(np.abs(np.asarray(x, np.float64)))) for x in a if np.size(x)), default=0.0)


def reference_float64(entry: SolverEntry) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Return the float64 step-map inputs and outputs of the row's smoke case (the verification reference).

    Parameters
    ----------
    entry : SolverEntry
        Registry row.

    Returns
    -------
    tuple
        ``(inputs, outputs)`` as tuples of NumPy arrays.
    """
    sm = step_map(entry.metadata.key, entry.smoke_case(), jnp.float64)
    return sm.inputs, tuple(np.asarray(o) for o in sm.fn(*sm.inputs))


def absolute_errors(sm32: StepMap, runner: Runner, ref_out: tuple[Any, ...]) -> tuple[float, float, int]:
    """Return ``(max abs error, max abs reference value, n_ops)`` of ``runner`` against the float64 reference.

    Parameters
    ----------
    sm32 : StepMap
        Float32-policy step map of the row (supplies the inputs and the operation count).
    runner : callable
        Deployed artifact, ``runner(*leaves) -> leaves``.
    ref_out : tuple of ndarray
        Float64 final state.

    Returns
    -------
    tuple
        Absolute error, reference scale and operation count.
    """
    out = runner(*sm32.inputs)
    return _maxdiff(out, ref_out), _maxabs(ref_out), _n_ops(sm32)


def verification_smoke(entry: SolverEntry, runner: Runner, *, label: str) -> None:
    """Assert the runner's final state equals the float64 step map at float32 round-off.

    Parameters
    ----------
    entry : SolverEntry
        Registry row.
    runner : callable
        Deployed float32 artifact of the row's step map.
    label : str
        Prefix for the logged tolerance records.
    """
    sm32 = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)
    _, ref = reference_float64(entry)
    out = runner(*sm32.inputs)
    assert len(out) == len(ref)
    for i, (a, b) in enumerate(zip(out, ref, strict=True)):
        assert np.asarray(a).dtype == np.float32
        assert_array_roundoff(a, b, n_ops=_n_ops(sm32), dtype=np.float32, label=f"{label}:{entry.metadata.key}:leaf{i}")


def invariant_smoke(entry: SolverEntry, runner: Runner, *, label: str) -> tuple[str, ...]:
    """Re-check the row's claimed state-only invariants with the runner doing the stepping.

    Parameters
    ----------
    entry : SolverEntry
        Registry row.
    runner : callable
        Deployed float32 artifact of the row's step map.
    label : str
        Prefix for the logged tolerance records.

    Returns
    -------
    tuple of str
        The invariants that were checked (claimed by the row and in ``SMOKE_INVARIANTS``).
    """
    sm = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)
    model = sm.case.model
    n_ops = _n_ops(sm)
    out = runner(*sm.inputs)
    checked = tuple(i for i in SMOKE_INVARIANTS if i in entry.metadata.invariants)
    tag = f"{label}:{entry.metadata.key}"
    if "conservation" in checked:
        t0 = model.conserved_totals(sm.unflatten(sm.inputs))
        t1 = model.conserved_totals(sm.unflatten(out))
        assert_roundoff(
            float(jnp.max(jnp.abs(t1 - t0))),
            scale=float(jnp.max(jnp.abs(t0))),
            n_ops=n_ops,
            dtype=np.float32,
            label=f"{tag}:conservation",
        )
    if "steady_state" in checked:
        assert_roundoff(
            _maxdiff(out, sm.inputs),
            scale=_maxabs(sm.inputs),
            n_ops=n_ops,
            dtype=np.float32,
            label=f"{tag}:steady_state",
        )
    if "translation" in checked:
        shifted = tuple(np.roll(x, 1, axis=0) for x in sm.inputs)
        b = runner(*shifted)
        for i, (x, y) in enumerate(zip(out, b, strict=True)):
            assert_array_roundoff(
                np.roll(x, 1, axis=0), y, n_ops=n_ops, dtype=np.float32, label=f"{tag}:translation:{i}"
            )
    return checked
