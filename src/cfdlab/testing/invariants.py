# why: third-party typing gap (jax.numpy asarray/zeros and jax.jvp signatures), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Catalog of physical and numerical invariants (KICKOFF Appendix C7).

``CATALOG`` maps an invariant name to ``check(entry, case) -> None``. A check raises
``ToleranceError`` (via ``cfdlab.testing.tolerances``) when the invariant is violated.

Implemented checks: ``conservation``, ``steady_state``, ``translation``, ``dt_independence`` and
``free_stream`` (Phase 01, uniform-state preservation; the GCL proper is P04-C03 / P7F-C06), and
``positivity`` and ``entropy`` (Phase 03; the model supplies the quantities through the runtime-checkable
Protocols ``PositivityModel`` and ``EntropyModel``), ``rotation_reflection`` (Phase 04; the model supplies its
symmetry actions through the runtime-checkable Protocol ``SymmetricModel``), and ``energy_budget`` and
``galilean`` (Phase 05; the model
implements the IC-1 mixins ``AbstractEnergyBudget`` and ``AbstractGalilean``, and ``galilean`` reads the
refinement family ``SolverEntry.refine``; ``energy_budget`` raises ``ValueError`` on wall axes in Phase 05), and
``limits`` (Phase 10; the model supplies its reduced limits through the runtime-checkable Protocol ``LimitModel``
returning ``LimitSpec`` records, whose ``n_ops`` counts implicit solves, the dense LU as ``M^3`` per Newton
iteration). The other
names are registered so metadata can reference them, and raise ``NotImplementedError``
naming the phase that provides the operator they need (a solver claiming one of them
fails its generated test until that phase lands). See docs/decisions/invariants.md.

Generated tests use::

    @pytest.mark.invariants
    @pytest.mark.parametrize("entry,inv", invariant_cases(registry.ALL), ids=case_id)
    def test_invariant(entry, inv):
        CATALOG[inv](entry, entry.smoke_case())
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable
from typing import Any, ClassVar, Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from cfdlab.core.field import uniform_like
from cfdlab.core.interfaces import (
    AbstractEnergyBudget,
    AbstractGalilean,
    AbstractModel,
    AbstractObservable,
    AbstractTimeStepper,
    Case,
    EnergyBudget,
    Field,
    Params,
    PyTree,
    SnapshotRecorder,
    SolverEntry,
)
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_convergence_order,
    assert_positive,
    assert_roundoff,
    roundoff_atol,
)
from cfdlab.time.integrate import integrate

__all__ = [
    "CATALOG",
    "Check",
    "EntropyModel",
    "LimitModel",
    "LimitSpec",
    "PositivityModel",
    "SymmetricModel",
    "case_id",
    "invariant_cases",
    "run_case",
]

Check = Callable[[SolverEntry, Case], None]


def _run_body(
    model: AbstractModel[Any],
    stepper: AbstractTimeStepper[Any, Any],
    state0: PyTree,
    params: Params,
    dt: float,
    n_steps: int,
) -> PyTree:
    """Traced body of ``_run_compiled``: ``n_steps`` steps of ``dt`` as one snapshot, no checkpointing."""
    s, _ = integrate(
        model,
        stepper,
        state0,
        t0=0.0,
        dt=dt,
        n_snapshots=1,
        recorder=SnapshotRecorder(observables=(), every=n_steps),
        params=params,
        checkpoint_inner=False,
    )
    return s


# IC-1 (docs/design/phase-04.md section 14.1): array leaves of model, stepper, state0 and params are traced,
# static fields and the Python scalars dt and n_steps are hashed, so equal-structure calls reuse one program.
_run_compiled = eqx.filter_jit(_run_body)


def run_case(
    case: Case, *, state0: PyTree | None = None, dt: float | None = None, n_steps: int | None = None
) -> PyTree:
    """Advance ``case`` with ``cfdlab.time.integrate`` and return the final state.

    The run is one compiled program per model structure (interface change IC-1, docs/decisions/interfaces.md):
    ``_run_compiled`` takes the model, stepper, initial state and parameters as pytree arguments (array leaves
    traced, static fields hashed) and ``dt`` and ``n_steps`` as static Python scalars, so re-runs with new
    initial states (translation, free_stream, rotation_reflection) reuse the compiled program.

    Parameters
    ----------
    case : Case
        Case to run.
    state0 : PyTree, optional
        Override of the initial state.
    dt : float, optional
        Override of the time step.
    n_steps : int, optional
        Override of the number of steps.

    Returns
    -------
    PyTree
        State after ``n_steps`` steps.
    """
    return _run_compiled(
        case.model,
        case.stepper,
        case.state0 if state0 is None else state0,
        case.params,
        case.dt if dt is None else dt,
        case.n_steps if n_steps is None else n_steps,
    )


def _dtype(tree: PyTree) -> Any:
    return jnp.result_type(*jax.tree.leaves(tree))


def _maxabs(tree: PyTree) -> float:
    return max((float(jnp.max(jnp.abs(x))) for x in jax.tree.leaves(tree) if jnp.size(x)), default=0.0)


def _maxdiff(a: PyTree, b: PyTree) -> float:
    return max(
        (float(jnp.max(jnp.abs(x - y))) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)),
        default=0.0,
    )


def _conservation(entry: SolverEntry, case: Case) -> None:
    """Check that conserved totals drift by at most round-off over ``case.n_steps`` steps."""
    t0 = case.model.conserved_totals(case.state0)
    if jnp.size(t0) == 0:
        raise ValueError(f"{entry.metadata.key}: claims conservation but conserved_totals is empty")
    t1 = case.model.conserved_totals(run_case(case))
    assert_roundoff(
        float(jnp.max(jnp.abs(t1 - t0))),
        scale=float(jnp.max(jnp.abs(t0))),
        n_ops=case.n_steps * case.model.ops_per_step(),
        dtype=_dtype(case.state0),
        label=f"{entry.metadata.key}:conservation",
    )


def _steady_state(entry: SolverEntry, case: Case) -> None:
    """Check that the exact steady state of the smoke case stays steady."""
    s1 = run_case(case)
    assert_roundoff(
        _maxdiff(s1, case.state0),
        scale=_maxabs(case.state0),
        n_ops=case.n_steps * case.model.ops_per_step(),
        dtype=_dtype(case.state0),
        label=f"{entry.metadata.key}:steady_state",
    )


def _translation(entry: SolverEntry, case: Case) -> None:
    """Check that a whole-cell periodic shift along axis 0 commutes with the time step."""

    def roll1(x: Any) -> Any:
        return jnp.roll(x, 1, axis=0)

    def roll(t: PyTree) -> PyTree:
        return jax.tree.map(roll1, t)

    a = roll(run_case(case))
    b = run_case(case, state0=roll(case.state0))
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        assert_array_roundoff(
            np.asarray(y),
            np.asarray(x),
            n_ops=case.n_steps * case.model.ops_per_step(),
            dtype=_dtype(case.state0),
            label=f"{entry.metadata.key}:translation",
        )


def _dt_independence(entry: SolverEntry, case: Case) -> None:
    """Check that halving dt changes the solution by O(dt^q), q = stepper order."""
    q = type(case.stepper).order
    sols = [run_case(case, dt=case.dt / 2**j, n_steps=case.n_steps * 2**j) for j in range(5)]
    diffs = [_maxdiff(sols[j], sols[j + 1]) for j in range(4)]
    hs = [case.dt / 2**j for j in range(4)]
    assert_convergence_order(
        hs,
        diffs,
        expected=float(q),
        reference_abs=_maxabs(sols[-1]),
        label=f"{entry.metadata.key}:dt_independence",
        dtype=_dtype(case.state0),
        n_ops_hint=case.n_steps * 16 * case.model.ops_per_step(),
    )


def _free_stream(entry: SolverEntry, case: Case) -> None:
    """Check that the semi-discrete operator preserves a uniform state (free-stream preservation).

    Motivation: Thomas and Lombard 1979 (doi:10.2514/3.61273); Visbal and Gaitonde 2002
    (doi:10.1006/jcph.2002.7117). This is NOT the discrete geometric conservation law proper
    (metric identities of curvilinear or moving meshes, face normals and areas; that is P7F-C06).
    For a tensor-product finite-volume update (P04-C03) free-stream preservation is structural:
    every face flux of a uniform state is the same ``f(u)``, so the telescoping difference vanishes
    whatever the cell widths. Likewise a paired-antisymmetric stencil gives
    ``D(const) = 0`` bitwise for any Jacobian, so such models pass regardless of the metric. A model
    whose operator couples a metric (for example ``(1/J) d(J u)/dxi``) with an inconsistent ``J``
    fails. Each leaf of ``state0`` is replaced by its per-component mean; a zero state proves
    nothing for linear models and raises ``ValueError``.

    State convention: leaves are ``Field`` objects (per-component mean over points) or arrays with
    ``ndim <= 1`` (mean) or an explicit trailing component axis with ``ndim >= 3``. A bare
    2D array is ambiguous (grid or component axis) and raises ``ValueError``.
    """

    def uniform(x: Any) -> Any:
        if isinstance(x, Field):
            return uniform_like(x)
        a: Any = x
        if a.ndim == 2:
            raise ValueError(
                f"{entry.metadata.key}: free_stream cannot tell the component axis of a bare 2D state "
                f"{a.shape}; use a Field leaf or an explicit trailing component axis (ndim >= 3)"
            )
        if a.ndim >= 3:
            return jnp.broadcast_to(jnp.mean(a, axis=tuple(range(a.ndim - 1)), keepdims=True), a.shape)
        return jnp.broadcast_to(jnp.mean(a), a.shape)

    s_inf = jax.tree.map(uniform, case.state0, is_leaf=lambda x: isinstance(x, Field))
    scale = _maxabs(s_inf)
    if scale == 0.0:
        raise ValueError(f"{entry.metadata.key}: free_stream needs a state with a nonzero mean")
    s1 = run_case(case, state0=s_inf)
    assert_roundoff(
        _maxdiff(s1, s_inf),
        scale=scale,
        n_ops=case.n_steps * case.model.ops_per_step(),
        dtype=_dtype(s_inf),
        label=f"{entry.metadata.key}:free_stream",
    )


@runtime_checkable
class PositivityModel(Protocol):
    """A model whose state has parts that must stay strictly positive (for Euler: density and pressure)."""

    def positive_parts(self, s: PyTree) -> Float[Array, "*pts npos"]:
        """Return the positive parts of ``s``, a trailing axis of length ``npos``."""
        ...


@runtime_checkable
class EntropyModel(Protocol):
    """A model with a convex entropy ``eta``: total entropy ``h sum eta(u_i)`` and its scale ``h sum |eta(u_i)|``."""

    def total_entropy(self, s: PyTree) -> Float[Array, ""]:
        """Return the total entropy of ``s``."""
        ...

    def entropy_scale(self, s: PyTree) -> Float[Array, ""]:
        """Return the magnitude scale of the total entropy (sum of the absolute summands)."""
        ...


class _ModelProbe(AbstractObservable):
    """Final. Records ``reduce(getattr(model, method)(s))`` with ``reduce`` = ``min`` or the identity.

    Used by the ``positivity`` and ``entropy`` checks to record a model quantity at every step.
    """

    name: ClassVar[str] = "model_probe"
    units: ClassVar[str] = "1"
    model: Any
    method: str = eqx.field(static=True)
    take_min: bool = eqx.field(static=True)

    def __call__(self, s: PyTree, t: Any, params: Params) -> Float[Array, ""]:
        """Return the probed quantity of ``s`` (``t`` and ``params`` are unused)."""
        v = getattr(self.model, self.method)(s)
        return jnp.min(v) if self.take_min else v


def _record_body(
    model: AbstractModel[Any],
    stepper: AbstractTimeStepper[Any, Any],
    state0: PyTree,
    params: Params,
    dt: float,
    n_steps: int,
    probes: tuple[_ModelProbe, ...],
) -> tuple[Any, ...]:
    """Traced body of ``_record_compiled``: every probe after each of ``n_steps`` steps."""
    _, series = integrate(
        model,
        stepper,
        state0,
        t0=0.0,
        dt=dt,
        n_snapshots=n_steps,
        recorder=SnapshotRecorder(observables=probes, every=1),
        params=params,
        checkpoint_inner=False,
    )
    return series


# IC-1: one compile per model structure and probe set (the probes carry the model as a pytree field).
_record_compiled = eqx.filter_jit(_record_body)


def _record(case: Case, probes: tuple[_ModelProbe, ...]) -> list[Any]:
    """Run ``case`` recording every probe after each step; return each series with the initial value first."""
    series = _record_compiled(case.model, case.stepper, case.state0, case.params, case.dt, case.n_steps, probes)
    out: list[Any] = []
    for p, ys in zip(probes, series, strict=True):
        y0 = np.asarray(p(case.state0, 0.0, case.params), float).reshape(1)
        out.append(np.concatenate([y0, np.asarray(ys, float).ravel()]))
    return out


def _positivity(entry: SolverEntry, case: Case) -> None:
    """Check that every positive part stays finite and ``> 0`` at the start and after every step.

    ``ValueError`` if the model is not a ``PositivityModel`` or has ``npos == 0``. The minimum over cells and
    parts is recorded at every step and passed to ``assert_positive`` with
    ``scale = max |positive_parts(state0)|``.
    """
    key = entry.metadata.key
    model = case.model
    if not isinstance(model, PositivityModel):
        raise ValueError(f"{key}: claims positivity but the model is not a PositivityModel (no positive_parts)")
    parts0 = model.positive_parts(case.state0)
    if jnp.ndim(parts0) == 0 or jnp.shape(parts0)[-1] == 0:
        raise ValueError(f"{key}: claims positivity but positive_parts has npos == 0")
    (mins,) = _record(case, (_ModelProbe(model, "positive_parts", True),))
    assert_positive(mins, scale=_maxabs(parts0), label=f"{key}:positivity")


def _entropy(entry: SolverEntry, case: Case) -> None:
    """Check the discrete entropy inequality ``S_{k+1} <= S_k`` to round-off at every step.

    ``ValueError`` unless the model is an ``EntropyModel``. For each step ``k``,
    ``assert_roundoff(max(S_{k+1} - S_k, 0), scale = A_k + A_{k+1}, n_ops = ops_per_step)`` with ``S`` the total
    entropy and ``A`` the entropy scale. On a periodic domain the total entropy of an entropy-satisfying scheme
    cannot increase (Tadmor 1987, doi:10.1090/S0025-5718-1987-0890255-3; Osher 1984, doi:10.1137/0721016).
    """
    key = entry.metadata.key
    model = case.model
    if not isinstance(model, EntropyModel):
        raise ValueError(f"{key}: claims entropy but the model is not an EntropyModel")
    s, a = _record(
        case,
        (_ModelProbe(model, "total_entropy", False), _ModelProbe(model, "entropy_scale", False)),
    )
    n_ops = case.model.ops_per_step()
    dtype = _dtype(case.state0)
    for k in range(case.n_steps):
        assert_roundoff(
            max(float(s[k + 1] - s[k]), 0.0),
            scale=float(a[k] + a[k + 1]),
            n_ops=n_ops,
            dtype=dtype,
            label=f"{key}:entropy",
        )


def _rate_rhs(model: Any, s: PyTree, t: Any, params: Params) -> PyTree:
    """Return ``F(s) = explicit_rhs(s) + implicit_rhs(s)``."""
    return jax.tree.map(jnp.add, model.explicit_rhs(s, t, params), model.implicit_rhs(s, t, params))


def _budget_sum(budget: EnergyBudget) -> Any:
    return sum(budget.terms.values(), jnp.zeros((), jnp.result_type(budget.scale)))


@eqx.filter_jit
def _budget_start(model: Any, stepper: Any, s0: PyTree, dt: Any, params: Params) -> Any:
    """Return ``(stepper state, E_0, sum(B_0.terms))`` at ``t = 0`` (jitted)."""
    t0 = jnp.zeros((), dt.dtype)
    ss0 = stepper.init(model, s0, t0, dt, params)
    return ss0, model.kinetic_energy(s0), _budget_sum(model.energy_budget(s0, t0, params))


@eqx.filter_jit
def _budget_chunk(model: Any, stepper: Any, s: PyTree, ss: Any, m0: Any, dt: Any, params: Params, length: int) -> Any:
    """Advance ``length`` steps (static) by one ``lax.scan``; return the carry and ``(E, sum(B.terms))`` per step.

    Step ``m = m0 + i`` starts at ``t_m = m dt`` and its budget is evaluated at ``t_m + dt``, as in a host loop
    over ``stepper.step``. Every refinement level reuses the one compilation of a chunk of ``length`` steps.
    """

    def body(carry: Any, m: Any) -> Any:
        s, ss = carry
        t = m * dt
        s1, ss1 = stepper.step(model, s, ss, t, dt, params)
        return (s1, ss1), (model.kinetic_energy(s1), _budget_sum(model.energy_budget(s1, t + dt, params)))

    (s, ss), (es, bs) = jax.lax.scan(body, (s, ss), m0 + jnp.arange(length, dtype=dt.dtype))
    return s, ss, es, bs


def _closure_defect(
    model: Any, stepper: Any, s0: PyTree, dt: float, params: Params, n_chunks: int, length: int
) -> tuple[float, float, list[PyTree]]:
    """Return ``(max_m |(E_{m+1} - E_m)/dt - (B_m + B_{m+1})/2|, max_m |B_m|, states)`` for ``n_chunks x length`` steps.

    The chunks run back to back on the device; ``E_m`` and ``B_m`` are read back once, after the last chunk, and the
    trapezoid defect is formed in float64 NumPy. ``states[c]`` is the state after ``c`` chunks, ``c = 0..n_chunks``.
    """
    dt_a = jnp.asarray(dt, _dtype(s0))
    ss, e0, b0 = _budget_start(model, stepper, s0, dt_a, params)
    es, bs, s, states = [e0[None]], [b0[None]], s0, [s0]
    for c in range(n_chunks):
        s, ss, e, b = _budget_chunk(model, stepper, s, ss, jnp.asarray(c * length, dt_a.dtype), dt_a, params, length)
        es.append(e)
        bs.append(b)
        states.append(s)
    e_all = np.asarray(jnp.concatenate(es), np.float64)
    b_all = np.asarray(jnp.concatenate(bs), np.float64)
    d = np.abs((e_all[1:] - e_all[:-1]) / dt - 0.5 * (b_all[:-1] + b_all[1:]))
    return float(np.max(d)), float(np.max(np.abs(b_all))), states


@eqx.filter_jit
def _identity_terms(model: Any, s: PyTree, t: Any, params: Params) -> Any:
    """Return ``(rate - sum(B.terms), B.scale + sum |B.terms|)``, ``rate = <dE/ds, F(s)>`` by ``jax.jvp`` (jitted)."""
    rate = jax.jvp(model.kinetic_energy, (s,), (_rate_rhs(model, s, t, params),))[1]
    b = model.energy_budget(s, t, params)
    absum = sum((jnp.abs(v) for v in b.terms.values()), jnp.zeros((), jnp.result_type(b.scale)))
    return rate - _budget_sum(b), b.scale + absum


def _energy_budget(entry: SolverEntry, case: Case) -> None:
    """Check the semi-discrete energy identity and the per-step closure of the budget (contract 05 section 6.1).

    ``ValueError`` unless the model is an ``AbstractEnergyBudget``, if a grid axis of the model is not periodic
    (Phase 05 has no boundary-work term) or if ``case.n_steps`` is not divisible by 4.

    1. Identity at ``s_k`` (the state after ``k n / 4`` steps of the ``j = 0`` rollout of step 2), ``k = 0..4``:
       ``rate = <dE/ds, F(s_k)>`` by ``jax.jvp`` with ``F = explicit_rhs + implicit_rhs``,
       ``assert_roundoff(rate - sum(B.terms), scale = B.scale + sum |terms|, n_ops = ops_per_step)``.
    2. Closure: ``dt_j = dt / 2^j``, ``M_j = n 2^j`` steps, ``d_j = max_m |(E_{m+1} - E_m)/dt_j - (B_m + B_{m+1})/2|``
       (trapezoid rule), ``assert_convergence_order(expected = min(order, 2), reference_abs = max_m |B_m|,
       n_ops_hint = M_4 ops_per_step)``.
    """
    key = entry.metadata.key
    model, params, n = case.model, case.params, case.n_steps
    if not isinstance(model, AbstractEnergyBudget):
        raise ValueError(f"{key}: claims energy_budget but the model is not an AbstractEnergyBudget")
    periodic = getattr(getattr(model, "grid", None), "periodic", None)
    if periodic is not None and not all(periodic):
        raise ValueError(
            f"{key}: energy_budget needs a fully periodic grid in Phase 05 (no boundary-work term), "
            f"got periodic={tuple(periodic)}"
        )
    if n % 4 != 0 or n == 0:
        raise ValueError(f"{key}: energy_budget needs case.n_steps divisible by 4, got {n}")
    dtype = _dtype(case.state0)
    q = n // 4
    hs: list[float] = []
    errs: list[float] = []
    b_max = 0.0
    for j in range(5):
        dt = case.dt / 2**j
        d, b_level, states = _closure_defect(model, case.stepper, case.state0, dt, params, 4 * 2**j, q)
        if j == 0:  # the states after k n / 4 steps of the j = 0 rollout are the identity states s_k
            for k in range(5):
                defect, scale = _identity_terms(model, states[k], jnp.asarray(k * q * case.dt, dtype), params)
                assert_roundoff(
                    float(defect),
                    scale=float(scale),
                    n_ops=model.ops_per_step(),
                    dtype=dtype,
                    label=f"{key}:energy_budget:identity",
                )
        b_max = max(b_max, b_level)
        hs.append(dt)
        errs.append(d)
    assert_convergence_order(
        hs,
        errs,
        expected=float(min(type(case.stepper).order, 2)),
        reference_abs=b_max,
        label=f"{key}:energy_budget",
        dtype=dtype,
        n_ops_hint=n * 16 * model.ops_per_step(),
    )


def _galilean(entry: SolverEntry, case: Case) -> None:
    """Check Galilean invariance under a boost by one period per final time (contract 05 section 6.1).

    ``ValueError`` unless the model is an ``AbstractGalilean`` and ``entry.refine`` is set, or if
    ``galilean_lengths()`` is ``None`` on every axis. ``a`` is the first periodic axis; for level ``c = refine(k)``,
    ``T = c.n_steps c.dt``, ``U = L_a / T`` along ``a`` (zero elsewhere, any number of axes), and
    ``d_k = max |boost(run(c, boost(s0, U)), -U) - run(c, s0)|`` (the boost moves the solution by exactly one
    period). Spectral rows (``space_order is None``): ``assert_roundoff(d_0, scale = max |run(c0, boost(s0, U))|,
    n_ops = c0.n_steps ops_per_step)``. Otherwise ``assert_convergence_order(hs = 2^-k, k = 0..3,
    expected = space_order, reference_abs = max |U| + max |s0|, n_ops_hint = c3.n_steps ops_per_step)``.
    """
    key = entry.metadata.key
    if not isinstance(case.model, AbstractGalilean):
        raise ValueError(f"{key}: claims galilean but the model is not an AbstractGalilean")
    refine = entry.refine
    if refine is None:
        raise ValueError(f"{key}: claims galilean but entry.refine is None (a refinement family is required)")
    c0 = refine(0)
    model0: Any = c0.model
    lengths = model0.galilean_lengths()
    periodic_axes = [d for d, length in enumerate(lengths) if length is not None]
    if not periodic_axes:
        raise ValueError(f"{key}: galilean_lengths() is None on every axis, no periodic axis to boost along")
    a = periodic_axes[0]
    label = f"{key}:galilean"
    dtype = _dtype(c0.state0)

    def defect(c: Case) -> tuple[float, float, PyTree]:
        """Return ``(d, U_a, run(c, boost(s0, U)))`` for one level."""
        model: Any = c.model
        u_a = float(lengths[a]) / (c.n_steps * c.dt)
        u = tuple(u_a if d == a else 0.0 for d in range(len(lengths)))
        boosted = run_case(c, state0=model.boost(c.state0, u))
        back = model.boost(boosted, tuple(-x for x in u))
        return _maxdiff(back, run_case(c)), u_a, boosted

    order = entry.metadata.space_order
    if order is None:
        d0, _, boosted0 = defect(c0)
        assert_roundoff(d0, scale=_maxabs(boosted0), n_ops=c0.n_steps * model0.ops_per_step(), dtype=dtype, label=label)
        return
    levels = [c0] + [refine(k) for k in range(1, 4)]
    results = [defect(c) for c in levels]
    c3: Any = levels[-1]
    assert_convergence_order(
        [2.0**-k for k in range(4)],
        [r[0] for r in results],
        expected=float(order),
        reference_abs=max(abs(r[1]) for r in results) + _maxabs(c0.state0),
        label=label,
        dtype=dtype,
        n_ops_hint=c3.n_steps * c3.model.ops_per_step(),
    )


@runtime_checkable
class SymmetricModel(Protocol):
    """A model with a symmetry group acting on its state (rotations and reflections of its grid).

    ``symmetry_actions()`` returns ``(name, g)`` pairs; each ``g`` maps a state to the transformed state of the same
    pytree structure, shape, dtype and weak type (index permutations and sign flips), so that the acted run reuses
    the compiled ``run_case`` program (IC-1). The model owns the actions because the group depends on its grid,
    boundary condition and state layout; models whose parameters transform under a symmetry return only the
    actions under which the parameters are invariant.
    """

    def symmetry_actions(self) -> tuple[tuple[str, Callable[[PyTree], PyTree]], ...]:
        """Return the ``(name, action)`` pairs of the model's symmetry group (identity excluded)."""
        ...


def _rotation_reflection(entry: SolverEntry, case: Case) -> None:
    """Check equivariance ``S(g s0) = g S(s0)`` of the time-stepping map ``S`` for every model symmetry ``g``.

    ``ValueError`` unless the model is a ``SymmetricModel`` with at least one action, and for an action that does not
    move the initial state (``max |g(s0) - s0| <= roundoff_atol(n_ops, max |s0|)``: the check would prove nothing,
    the ``free_stream`` zero-state precedent). Per leaf ``assert_array_roundoff(S(g s0), g S(s0))`` with ``n_ops =
    n_steps x ops_per_step``. ``g(s0)`` is passed to ``run_case`` as returned (no dtype or weak-type coercion), so
    every acted run reuses the compiled program (IC-1).
    """
    key = entry.metadata.key
    model = case.model
    if not isinstance(model, SymmetricModel):
        raise ValueError(f"{key}: claims rotation_reflection but the model is not a SymmetricModel")
    actions = model.symmetry_actions()
    if len(actions) == 0:
        raise ValueError(f"{key}: rotation_reflection needs at least one action, symmetry_actions() is empty")
    s0 = case.state0
    n_ops = case.n_steps * case.model.ops_per_step()
    dtype = _dtype(s0)
    s1 = run_case(case)
    for name, g in actions:
        moved = g(s0)
        if _maxdiff(moved, s0) <= roundoff_atol(n_ops, _maxabs(s0), dtype):
            raise ValueError(f"{key}: action {name!r} does not move the initial state; the check would prove nothing")
        got = run_case(case, state0=moved)
        want = g(s1)
        for x, y in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
            assert_array_roundoff(
                np.asarray(x), np.asarray(y), n_ops=n_ops, dtype=dtype, label=f"{key}:rotation_reflection:{name}"
            )


def _same_params(params: Params) -> Params:
    """Default ``LimitSpec.params_override``: return ``params`` unchanged (the same object)."""
    return params


@dataclasses.dataclass(frozen=True)
class LimitSpec:
    """A limit of a full model in which it reduces to another model (the ``limits`` invariant).

    Parameters
    ----------
    name : str
        Human-readable name of the limit, for example ``"nu_t -> 0 (laminar)"``; it ends the check's label.
    state0 : PyTree
        A state of the full model in the limit (for example zero turbulence variables).
    reduced : Case
        The reduced model, its stepper and parameters; its ``dt`` and ``n_steps`` are replaced by the full case's.
    project : callable
        Map from a full state to a reduced state.
    n_ops : int
        Operations of one full step, implicit solves included: a dense LU of ``M`` unknowns inside ``n_newton``
        Newton iterations counts ``n_newton * (ops_residual + M^3)`` (Phase 10 amendment A2).
    params_override : callable, optional
        Map ``params -> params`` applied to the full case's parameters for the full-model run of this limit (for
        example a model coefficient set to 0); default identity, which returns its argument unchanged (Phase 10
        amendment 1).
    """

    name: str
    state0: PyTree
    reduced: Case
    project: Callable[[PyTree], PyTree]
    n_ops: int
    params_override: Callable[[Params], Params] = _same_params


@runtime_checkable
class LimitModel(Protocol):
    """A model with limits in which it reduces to another model (for a RANS closure: ``nu_t -> 0``, laminar)."""

    def limits(self) -> tuple[LimitSpec, ...]:
        """Return the model's limit specifications."""
        ...


def _limits(entry: SolverEntry, case: Case) -> None:
    """Check limit consistency ``project(S_full(s0)) = S_reduced(project(s0))`` to round-off for every spec.

    ``ValueError`` unless the model is a ``LimitModel`` with at least one spec. For each spec the full case runs from
    ``spec.state0`` with parameters ``spec.params_override(case.params)`` (identity by default) and the reduced case
    from ``spec.project(spec.state0)``, both with the full case's ``dt`` and ``n_steps``; per leaf
    ``assert_array_roundoff(project(full), reduced, n_ops = n_steps * spec.n_ops)`` (scale ``max |reduced|`` inside
    the helper), label ``key:limits:name``.
    """
    key = entry.metadata.key
    model = case.model
    if not isinstance(model, LimitModel):
        raise ValueError(f"{key}: claims limits but the model is not a LimitModel (no limits())")
    specs = model.limits()
    if len(specs) == 0:
        raise ValueError(f"{key}: limits needs at least one spec, limits() is empty")
    for spec in specs:
        full = dataclasses.replace(case, params=spec.params_override(case.params))
        a = spec.project(run_case(full, state0=spec.state0))
        b = run_case(spec.reduced, state0=spec.project(spec.state0), dt=case.dt, n_steps=case.n_steps)
        n_ops = case.n_steps * spec.n_ops
        dtype = _dtype(spec.state0)
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            assert_array_roundoff(
                np.asarray(x), np.asarray(y), n_ops=n_ops, dtype=dtype, label=f"{key}:limits:{spec.name}"
            )


def _deferred(name: str, phase: str) -> Check:
    def check(entry: SolverEntry, case: Case) -> None:
        raise NotImplementedError(
            f"invariant {name!r} needs operators from Phase {phase}; claimed by {entry.metadata.key}"
        )

    check.__doc__ = f"Invariant {name!r}: implemented in Phase {phase}."
    return check


CATALOG: dict[str, Check] = {
    "conservation": _conservation,
    "steady_state": _steady_state,
    "free_stream": _free_stream,
    "translation": _translation,
    "rotation_reflection": _rotation_reflection,
    "galilean": _galilean,
    "similarity": _deferred("similarity", "13"),
    "positivity": _positivity,
    "entropy": _entropy,
    "energy_budget": _energy_budget,
    "dt_independence": _dt_independence,
    "limits": _limits,
}


def invariant_cases(entries: Iterable[SolverEntry]) -> list[tuple[SolverEntry, str]]:
    """Return every ``(entry, invariant)`` pair claimed in the entries' metadata.

    Parameters
    ----------
    entries : iterable of SolverEntry
        Registry entries.

    Returns
    -------
    list of tuple
        Pairs sorted by invariant name within each entry.

    Raises
    ------
    KeyError
        If an entry claims an invariant missing from ``CATALOG``.
    """
    out: list[tuple[SolverEntry, str]] = []
    for e in entries:
        for inv in sorted(e.metadata.invariants):
            if inv not in CATALOG:
                raise KeyError(f"{e.metadata.key}: invariant {inv!r} not in CATALOG")
            out.append((e, inv))
    return out


def case_id(value: object) -> str:
    """Return a pytest id: the registry key for entries, the name for invariants."""
    if isinstance(value, SolverEntry):
        return value.metadata.key
    return str(value)
