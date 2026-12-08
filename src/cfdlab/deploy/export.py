# why: third-party typing gap (jax.export and jax.tree signatures are partially Unknown), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Export of a registry row's step map to StableHLO with ``jax.export`` (P15-C01).

Discretization: none. A registry row's smoke case is advanced ``n_steps`` times by ``cfdlab.time.integrate``; the
whole run is one pure function ``F`` of the flattened initial state. The model, stepper and parameters are closed
over (baked into the artifact as constants), so ``F`` takes the state leaves as its only arguments and returns the
final state leaves. ``export_step_map`` traces ``F`` once, ``serialize`` writes the StableHLO artifact to bytes and
``deserialize`` reads it back with no Python source: rerunning the deserialized artifact cannot retrace ``F``.
``TraceCounter`` counts Python-level traces so a test can assert that.

Precision policy: ``cast_floating`` converts floating (and complex) leaves of the case to the policy dtype before
tracing, so the float32 artifact has float32 constants throughout (float64 is the reference; float32 the edge
policy).

AD modes: not applicable (the exported artifact is forward-only). Invariants: the artifact reproduces ``F`` itself
at round-off (same StableHLO, same XLA CPU backend), so every invariant of the row is inherited. Limitations: the
state must be a pytree of arrays (no Python-scalar leaves), shapes are static, and a row whose step map uses an op
that ``jax.export`` cannot serialize (host callbacks) is not exportable.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from cfdlab.core.interfaces import Case, PyTree, SolverEntry
from cfdlab.testing.invariants import _run_body

__all__ = [
    "DEPLOY_EQUATIONS",
    "DEPLOY_FAMILIES",
    "StepMap",
    "TraceCounter",
    "cast_floating",
    "deserialize",
    "export_step_map",
    "exportable_entries",
    "serialize",
    "step_map",
]

# Families whose step maps are exported and lowered by both edge runtimes. Rows are chosen by metadata from the
# registry, never by a hand-written key list. The "fd" rows (MAC and vorticity projection, an FFT or DST Poisson
# solve) and the particle, spectral (complex FFT), LES, ROM, DEM, CFD-DEM and 1D RANS (lineax LU custom call) rows are
# not in the set: measured on this machine, IREE 3.14.0 and TFLite (TensorFlow 2.20.0) cannot lower them, or the row
# cannot be built at float32 or exported at all (docs/decisions/deploy.md, "Excluded rows").
DEPLOY_FAMILIES: tuple[str, ...] = ("fv", "dg", "lbm")

# ``(family, equations)`` pairs selected inside a family that is otherwise excluded: the 0D RANS decay rows are
# explicit ODE systems (RK4, no linear solve) and pass export, IREE and LiteRT at the float32 policy tolerances; the
# 1D RANS channel rows use a lineax LU solve that lowers to a LAPACK custom call neither runtime has.
DEPLOY_EQUATIONS: tuple[tuple[str, str], ...] = (("rans", "rans0d"),)


def exportable_entries(entries: tuple[SolverEntry, ...]) -> tuple[SolverEntry, ...]:
    """Return the entries selected for edge deployment, in registration order.

    A row is selected when its family is in ``DEPLOY_FAMILIES`` or its ``(family, equations)`` pair is in
    ``DEPLOY_EQUATIONS``.

    Parameters
    ----------
    entries : tuple of SolverEntry
        Registry rows to filter (normally ``cfdlab.registry.ALL``).

    Returns
    -------
    tuple of SolverEntry
        Rows selected for edge deployment.
    """
    return tuple(
        e
        for e in entries
        if e.metadata.family in DEPLOY_FAMILIES or (e.metadata.family, e.metadata.equations) in DEPLOY_EQUATIONS
    )


class TraceCounter:
    """Wrap a callable and count how many times Python executes it (once per jit trace, never per call).

    Parameters
    ----------
    fn : callable
        Function to wrap.
    """

    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn
        self.count = 0

    def __call__(self, *args: Any) -> Any:
        """Run the wrapped function and record one execution."""
        self.count += 1
        return self._fn(*args)


def cast_floating(tree: PyTree, dtype: Any) -> PyTree:
    """Cast every floating array leaf of ``tree`` to ``dtype`` and every complex leaf to the matching complex dtype.

    Integer, boolean and non-array leaves are left alone.

    Parameters
    ----------
    tree : PyTree
        Model, state or parameters.
    dtype : dtype-like
        Target real floating dtype (``float32`` or ``float64``).

    Returns
    -------
    PyTree
        Tree with the same structure.
    """
    real = jnp.dtype(dtype)
    cplx = jnp.dtype(jnp.complex64 if real == jnp.float32 else jnp.complex128)

    def one(x: Any) -> Any:
        if not eqx.is_array(x):
            return x
        if jnp.issubdtype(x.dtype, jnp.complexfloating):
            return x.astype(cplx)
        if jnp.issubdtype(x.dtype, jnp.floating):
            return x.astype(real)
        return x

    return jax.tree.map(one, tree)


@dataclasses.dataclass(frozen=True, slots=True)
class StepMap:
    """Final. A registry row's whole-run step map as a function of the flattened state.

    Parameters
    ----------
    key : str
        Registry key of the row.
    dtype : str
        Policy dtype name of the real leaves.
    case : Case
        The cast case whose model, stepper and parameters are closed over.
    treedef : Any
        Tree structure of the state.
    inputs : tuple of ndarray
        The flattened initial state, as NumPy arrays.
    counter : TraceCounter
        Counts Python traces of the step function.
    fn : callable
        The jitted step function (flat leaves in, flat leaves out).
    """

    key: str
    dtype: str
    case: Case
    treedef: Any
    inputs: tuple[Any, ...]
    counter: TraceCounter
    fn: Any  # the jitted function, ``Callable[..., tuple[Array, ...]]`` (jax.jit returns an opaque Wrapped)

    def unflatten(self, leaves: Any) -> PyTree:
        """Rebuild the state pytree from flat leaves (NumPy leaves become JAX arrays, as the models require)."""
        return jax.tree.unflatten(self.treedef, [jnp.asarray(x) for x in leaves])

    def specs(self) -> tuple[jax.ShapeDtypeStruct, ...]:
        """Return the abstract input signature."""
        return tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in self.inputs)


def step_map(key: str, case: Case, dtype: Any) -> StepMap:
    """Build the step map of ``case`` at the policy dtype.

    Parameters
    ----------
    key : str
        Registry key, kept for reporting.
    case : Case
        Smoke case of the row (float64).
    dtype : dtype-like
        Policy dtype, ``float32`` or ``float64``.

    Returns
    -------
    StepMap
        The step map, with its jitted function and a trace counter.
    """
    model, stepper, state0, params = cast_floating((case.model, case.stepper, case.state0, case.params), dtype)
    leaves, treedef = jax.tree.flatten(state0)

    def run(*ls: Any) -> tuple[Any, ...]:
        s = _run_body(model, stepper, jax.tree.unflatten(treedef, list(ls)), params, case.dt, case.n_steps)
        return tuple(jax.tree.leaves(s))

    counter = TraceCounter(run)
    return StepMap(
        key=key,
        dtype=str(jnp.dtype(dtype)),
        case=dataclasses.replace(case, model=model, stepper=stepper, state0=state0, params=params),
        treedef=treedef,
        inputs=tuple(np.asarray(x) for x in leaves),
        counter=counter,
        fn=jax.jit(counter),
    )


def export_step_map(sm: StepMap) -> Any:
    """Trace the step map once and return the ``jax.export.Exported`` artifact (StableHLO, CPU).

    Parameters
    ----------
    sm : StepMap
        Step map from ``step_map``.

    Returns
    -------
    jax.export.Exported
        The exported computation.
    """
    return jax.export.export(sm.fn, platforms=("cpu",))(*sm.specs())


def serialize(exported: Any) -> bytes:
    """Serialize an ``Exported`` to a byte string (the on-disk artifact)."""
    return bytes(exported.serialize())


def deserialize(blob: bytes) -> Any:
    """Read an ``Exported`` back from ``serialize`` output; the result carries no Python source."""
    return jax.export.deserialize(bytearray(blob))
