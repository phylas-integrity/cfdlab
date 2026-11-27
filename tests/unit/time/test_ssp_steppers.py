"""cfdlab.time.ssp: SSP-RK2 (Heun) and SSP-RK3 in Shu-Osher form.

Laws checked: one step on the linear test equation ``y' = lambda y`` equals the stability
polynomial ``R(z) y0`` with ``z = lambda dt`` (``1 + z + z^2/2`` and ``sum_{k<=3} z^k/k!``; Hairer
and Wanner 1996, section IV.2); the quadrature order of each method on ``y' = p t^(p-1)`` (exact up
to ``p = order``, not beyond; Hairer, Norsett and Wanner 1993, section II.1), which checks the stage
times; the Shu-Osher convex-combination form equals the Butcher tableaus ``SSPRK2_TABLEAU`` and
``SSPRK3_TABLEAU`` (Shu and Osher 1988; Gottlieb, Shu and Tadmor 2001); the forward-Euler
non-expansion property at the SSP coefficient 1 (``dt`` at the forward-Euler limit); both model
parts (``explicit_rhs + implicit_rhs``) are advanced; plus the D4 unit-test checklist (shapes and
dtypes, vmap, jit versus eager, float32 preserved, ``check_grads``, no retracing, PyTree states,
driven by ``cfdlab.time.integrate``). No reference-registry key is used (all values derived).
The SSP steppers have no fields, so section 2.2 lists no ValueError rule for them.
"""

import dataclasses
import math
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, SnapshotRecorder, SolverMetadata
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK2, SSPRK3
from cfdlab.time.tableaus import SSPRK2_TABLEAU, SSPRK3_TABLEAU

pytestmark = pytest.mark.unit

_META = SolverMetadata(
    key="test.ssp_local",
    family="toy",
    equations="local",
    ad_modes=frozenset({"jvp", "vjp_unrolled"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)

STEPPERS = {"SSPRK2": SSPRK2(), "SSPRK3": SSPRK3()}
ORDERS = {"SSPRK2": 2, "SSPRK3": 3}
STAGES = {"SSPRK2": 2, "SSPRK3": 3}
QUAD_EXACT_MAX = {"SSPRK2": 2, "SSPRK3": 4}
TABLEAUS = {"SSPRK2": SSPRK2_TABLEAU, "SSPRK3": SSPRK3_TABLEAU}
NAMES = list(STEPPERS)
# A quadrature defect beyond the design order must exceed the round-off bound by this factor
# (a named threshold that defines "not exact", not an assertion tolerance).
NOT_EXACT_FACTOR = 1.0e3


class SplitLinear(AbstractModel[jax.Array]):
    """Final test model. ``y' = lam_e y + lam_i y`` with ``lam_e = params["le"]``, ``lam_i = params["li"]``."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return the explicit part."""
        return params["le"] * s

    def implicit_rhs(self, s, t, params):
        """Return the implicit part (advanced explicitly by these steppers)."""
        return params["li"] * s

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 4


class Quadrature(AbstractModel[jax.Array]):
    """Final test model. ``y' = p t^(p-1)`` (state independent), exact ``y(t) = y0 + t^p - t0^p``."""

    metadata: ClassVar[SolverMetadata] = _META
    p: int = eqx.field(static=True)

    def explicit_rhs(self, s, t, params):
        """Return the explicit part."""
        tt = jnp.asarray(t, s.dtype)
        return jnp.full_like(s, self.p * tt ** (self.p - 1))

    def implicit_rhs(self, s, t, params):
        """Return the implicit part (advanced explicitly by these steppers)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(jnp.inf, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 8


class Forced(AbstractModel[jax.Array]):
    """Final test model. ``y' = -k y + sin(w t)`` explicit and ``-a y^2`` implicit (nonlinear, time dependent)."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return the explicit part."""
        tt = jnp.asarray(t, s.dtype)
        return -params["k"] * s + jnp.sin(params["w"] * tt)

    def implicit_rhs(self, s, t, params):
        """Return the implicit part (advanced explicitly by these steppers)."""
        return -params["a"] * s**2

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 8


class ForcedCombined(AbstractModel[jax.Array]):
    """Final test model. The right-hand side of ``Forced`` entirely in ``explicit_rhs``."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return the explicit part."""
        tt = jnp.asarray(t, s.dtype)
        return (-params["k"] * s + jnp.sin(params["w"] * tt)) + (-params["a"] * s**2)

    def implicit_rhs(self, s, t, params):
        """Return the implicit part (advanced explicitly by these steppers)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 8


class Cubic(AbstractModel[jax.Array]):
    """Final test model. ``y' = -y^3`` explicit (forward Euler contracts the max-norm on ``|y| <= 1``, ``dt <= 1``)."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return the explicit part."""
        return -(s**3)

    def implicit_rhs(self, s, t, params):
        """Return the implicit part (advanced explicitly by these steppers)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        """Return the forward-Euler limit for ``|y| <= 1``."""
        return jnp.asarray(1.0, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 4


class TreeDecay(AbstractModel[dict]):
    """Final test model. Leafwise ``y' = -k y`` on a dict PyTree state."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return the explicit part."""
        return jax.tree.map(lambda x: -params["k"] * x, s)

    def implicit_rhs(self, s, t, params):
        """Return the implicit part (advanced explicitly by these steppers)."""
        return jax.tree.map(jnp.zeros_like, s)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,))

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 4


FORCED_PARAMS = {"k": jnp.asarray(0.8), "w": jnp.asarray(3.0), "a": jnp.asarray(0.4)}


def _y0(n=5, dtype=jnp.float64):
    return jnp.linspace(0.5, 1.5, n, dtype=dtype)


def _poly(z, order):
    """Stability polynomial ``sum_{k<=order} z^k/k!`` (explicit s = p methods, p <= 4)."""
    return sum(z**k / math.factorial(k) for k in range(order + 1))


def _step(name, model, s, t, dt, params):
    stepper = STEPPERS[name]
    ss = stepper.init(model, s, t, dt, params)
    return stepper.step(model, s, ss, t, dt, params)


@pytest.mark.parametrize("name", NAMES)
def test_is_final_stepper_with_classvar_order(name):
    """Contract section 3.2: each stepper implements AbstractTimeStepper, has no fields and a ClassVar order."""
    stepper = STEPPERS[name]
    assert isinstance(stepper, AbstractTimeStepper)
    assert dataclasses.fields(stepper) == ()
    assert type(stepper).order == ORDERS[name]
    assert "order" not in vars(stepper)


@pytest.mark.parametrize("name", NAMES)
def test_init_returns_none(name):
    """The one-step explicit methods keep no stepper state (SState = None)."""
    assert STEPPERS[name].init(Forced(), _y0(), 0.0, 0.1, FORCED_PARAMS) is None


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("z", [-2.5, -0.7, 0.3, 1.1])
def test_one_step_equals_closed_form(name, z):
    """One step on y' = lambda y equals R(z) y0, R the degree-p Taylor polynomial of exp (s = p, HW II IV.2).

    Both model parts are used (lambda = lam_e + lam_i, split 0.6 / 0.4), so the stepper must
    advance ``explicit_rhs + implicit_rhs``. Round-off: ``scale = sum_k |z|^k/k! max|y0|``,
    ``n_ops = 8 s + 8``.
    """
    dt = 0.25
    lam = z / dt
    params = {"le": jnp.asarray(0.6 * lam), "li": jnp.asarray(0.4 * lam)}
    y0 = _y0()
    y1, _ = _step(name, SplitLinear(), y0, 0.0, dt, params)
    expected = _poly(z, ORDERS[name]) * y0
    scale = _poly(abs(z), ORDERS[name]) * float(jnp.max(jnp.abs(y0)))
    defect = float(jnp.max(jnp.abs(y1 - expected)))
    assert_roundoff(defect, scale=scale, n_ops=8 * STAGES[name] + 8, dtype="float64", label=f"{name}_R(z={z})")


@pytest.mark.parametrize("name", NAMES)
def test_quadrature_order_and_stage_times(name):
    """On y' = p t^(p-1) the step is exact up to the quadrature degree QUAD_EXACT_MAX and not beyond.

    Hand-derived: ``sum_i b_i c_i^(p-1)`` is 1/p for p = 1, 2 and 1/2 != 1/3 at p = 3 (SSPRK2,
    ``b = (1/2, 1/2)``, ``c = (0, 1)``); for SSPRK3 (``b = (1/6, 1/6, 2/3)``, ``c = (0, 1, 1/2)``) it
    is also 1/p at p = 4 (1/6 + 1/12 = 1/4, a coincidence of the tableau) and 5/24 != 1/5 at p = 5.

    The quadrature conditions ``sum_i b_i c_i^(p-1) = 1/p`` (HNW I, section II.1) fail if a stage
    is evaluated at the wrong time, so this checks ``t + c_i dt`` and the use of ``t`` itself
    (``t = 0.3``, ``dt = 0.2``). Round-off: ``scale = 1 + (t + dt)^p + t^p``, ``n_ops = 8 s + 4 p``.
    """
    t, dt, q = 0.3, 0.2, QUAD_EXACT_MAX[name]
    assert q >= ORDERS[name]
    y0 = jnp.asarray([1.0])
    for p in range(1, q + 2):
        y1, _ = _step(name, Quadrature(p=p), y0, t, dt, {})
        exact = 1.0 + (t + dt) ** p - t**p
        scale = 1.0 + (t + dt) ** p + t**p
        n_ops = 8 * STAGES[name] + 4 * p
        defect = float(y1[0]) - exact
        if p <= q:
            assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"{name}_quad_p{p}")
        else:
            assert abs(defect) > NOT_EXACT_FACTOR * roundoff_atol(n_ops, scale, "float64")


def _butcher_step(tab, model, s, t, dt, params):
    """Test-local Butcher-form explicit RK step ``s + dt sum_i b_i k_i`` (no zero skipping)."""
    ks = []
    for i in range(len(tab.b)):
        u = s
        for j in range(i):
            u = u + dt * tab.a[i][j] * ks[j]
        ks.append(model.explicit_rhs(u, t + tab.c[i] * dt, params) + model.implicit_rhs(u, t + tab.c[i] * dt, params))
    out = s
    for i, b in enumerate(tab.b):
        out = out + dt * b * ks[i]
    return out


def test_hand_values_at_unit_forward_euler_step():
    """On y' = -y with dt = 1 (forward Euler maps y to 0): SSPRK2 gives 1/2 y0, SSPRK3 gives 1/3 y0 (hand computed).

    ``R(-1) = 1 - 1 + 1/2 = 1/2`` and ``1 - 1 + 1/2 - 1/6 = 1/3``. Round-off: scale 1, 12 operations.
    """
    params = {"le": jnp.asarray(-1.0), "li": jnp.asarray(0.0)}
    for name, expected in (("SSPRK2", 0.5), ("SSPRK3", 1.0 / 3.0)):
        y1, ss = _step(name, SplitLinear(), jnp.asarray([1.0]), 0.0, 1.0, params)
        assert ss is None
        assert_roundoff(float(y1[0]) - expected, scale=1.0, n_ops=12, dtype="float64", label=f"{name}_hand")


@pytest.mark.parametrize("name", NAMES)
def test_shu_osher_equals_butcher_tableau(name):
    """The Shu-Osher convex form equals the Butcher form of the same method (Shu-Osher 1988, GST 2001).

    Nonlinear, time-dependent model with both parts. Round-off: ``scale = max |y1|``, ``n_ops = 8 s + 8``.
    """
    y0, t, dt = _y0(), 0.4, 0.3
    y1, _ = _step(name, Forced(), y0, t, dt, FORCED_PARAMS)
    ref = _butcher_step(TABLEAUS[name], Forced(), y0, t, dt, FORCED_PARAMS)
    assert_array_roundoff(y1, ref, n_ops=8 * STAGES[name] + 8, dtype="float64", label=f"{name}_vs_butcher")


@pytest.mark.parametrize("name", NAMES)
def test_zero_rhs_returns_state(name):
    """With L = 0 the convex weights sum to one, so the step returns the state (partition of unity).

    Round-off: scale ``max |y0|``, ``n_ops = 8``.
    """
    params = {"le": jnp.asarray(0.0), "li": jnp.asarray(0.0)}
    y0 = _y0()
    y1, _ = _step(name, SplitLinear(), y0, 0.0, 0.7, params)
    assert_array_roundoff(y1, y0, n_ops=8, dtype="float64", label=f"{name}_partition_of_unity")


@pytest.mark.parametrize("name", NAMES)
def test_max_norm_non_expansive_at_forward_euler_limit(name):
    """SSP coefficient 1 (GST 2001): if forward Euler does not expand the max-norm, neither does the step.

    ``L(u) = -u^3`` on ``|u| <= 1`` with ``dt = 1/3``, inside the forward-Euler limit ``dt <= 1``
    (``|u - dt u^3| <= |u|``). The max-norm after one step must not exceed the initial one (an
    inequality, not a tolerance).
    """
    model = Cubic()
    y0 = jnp.linspace(-1.0, 1.0, 9)
    y1, _ = _step(name, model, y0, 0.0, 1.0 / 3.0, {})
    assert float(jnp.max(jnp.abs(y1))) <= float(jnp.max(jnp.abs(y0)))


@pytest.mark.parametrize("name", NAMES)
def test_both_parts_advanced(name):
    """The stepper advances ``explicit_rhs + implicit_rhs`` (contract section 2.2) on a nonlinear model.

    Splitting the same right-hand side across the two parts gives the same step as putting it all
    in ``explicit_rhs``. Round-off: ``scale = max |y1|``, ``n_ops = 8 s + 8``.
    """
    y0, t, dt = _y0(), 0.2, 0.3
    split, _ = _step(name, Forced(), y0, t, dt, FORCED_PARAMS)
    combined, _ = _step(name, ForcedCombined(), y0, t, dt, FORCED_PARAMS)
    assert_array_roundoff(split, combined, n_ops=8 * STAGES[name] + 8, dtype="float64", label=f"{name}_parts")


@pytest.mark.parametrize("name", NAMES)
def test_pytree_state(name):
    """A dict PyTree state is advanced leafwise, identically to each leaf advanced alone (contract 2.2)."""
    params = {"k": jnp.asarray(0.9)}
    state = {"a": jnp.linspace(0.0, 1.0, 4), "b": (jnp.full((2, 3), 2.0),)}
    out, _ = _step(name, TreeDecay(), state, 0.0, 0.1, params)
    assert jax.tree.structure(out) == jax.tree.structure(state)
    lin = {"le": params["k"] * -1.0, "li": jnp.asarray(0.0)}
    for leaf_out, leaf_in in zip(jax.tree.leaves(out), jax.tree.leaves(state), strict=True):
        ref, _ = _step(name, SplitLinear(), leaf_in, 0.0, 0.1, lin)
        assert leaf_out.shape == leaf_in.shape
        assert_array_roundoff(leaf_out, ref, n_ops=8 * STAGES[name] + 8, dtype="float64", label=f"{name}_tree")


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_dtype_preserved_and_jit_matches_eager(name, dtype):
    """float32 stays float32 and float64 stays float64 (weakly typed coefficients); jit equals eager.

    Round-off: ``scale = max |y1|``, ``n_ops = 8 s + 8`` in the state dtype.
    """
    params = {"k": jnp.asarray(0.8, dtype), "w": jnp.asarray(3.0, dtype), "a": jnp.asarray(0.4, dtype)}
    y0 = _y0(dtype=dtype)
    stepper = STEPPERS[name]

    def f(y, t):
        return stepper.step(Forced(), y, None, t, 0.1, params)[0]

    eager = f(y0, 0.2)
    jitted = jax.jit(f)(y0, 0.2)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert eager.shape == y0.shape
    label = f"{name}_jit_{jnp.dtype(dtype).name}"
    assert_array_roundoff(jitted, eager, n_ops=8 * STAGES[name] + 8, dtype=jnp.dtype(dtype).name, label=label)


@pytest.mark.parametrize("name", NAMES)
def test_vmap_over_initial_states(name):
    """Mapping with vmap over a batch of initial states equals stepping each state alone (shape (3, 5) kept)."""
    batch = jnp.stack([_y0(), 2.0 * _y0(), -_y0()])
    stepper = STEPPERS[name]

    def f(y):
        return stepper.step(Forced(), y, None, 0.2, 0.1, FORCED_PARAMS)[0]

    out = jax.vmap(f)(batch)
    assert out.shape == batch.shape
    ref = jnp.stack([f(row) for row in batch])
    assert_array_roundoff(out, ref, n_ops=8 * STAGES[name] + 8, dtype="float64", label=f"{name}_vmap")


@pytest.mark.parametrize("name", NAMES)
def test_check_grads_state_and_params(name):
    """Forward and reverse derivatives of one step w.r.t. state and params match finite differences."""
    stepper = STEPPERS[name]

    def f(y, k, a):
        params = {"k": k, "w": FORCED_PARAMS["w"], "a": a}
        return stepper.step(Forced(), y, None, 0.2, 0.1, params)[0]

    check_grads(f, (_y0(), jnp.asarray(0.8), jnp.asarray(0.4)), order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize("name", NAMES)
def test_traced_dt_and_no_retrace(name):
    """Time arguments may be traced (ScalarLike); repeated calls with new values do not retrace."""
    stepper = STEPPERS[name]

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(y, t, dt):
        return stepper.step(Forced(), y, None, t, dt, FORCED_PARAMS)[0]

    a = f(_y0(), jnp.asarray(0.2), jnp.asarray(0.1))
    b = f(2.0 * _y0(), jnp.asarray(0.5), jnp.asarray(0.05))
    ref, _ = _step(name, Forced(), 2.0 * _y0(), 0.5, 0.05, FORCED_PARAMS)
    assert a.shape == b.shape
    assert_array_roundoff(b, ref, n_ops=8 * STAGES[name] + 8, dtype="float64", label=f"{name}_traced")


@pytest.mark.parametrize("name", NAMES)
def test_integrate_equals_closed_form_power(name):
    """``integrate`` with n steps on y' = lambda y gives R(z)^n y0 (n = 12, z = -0.3).

    Round-off: ``scale = R(|z|)^n max |y0|``, ``n_ops = n (8 s + 8)``.
    """
    n, dt, z = 12, 0.1, -0.3
    params = {"le": jnp.asarray(0.5 * z / dt), "li": jnp.asarray(0.5 * z / dt)}
    rec = SnapshotRecorder(observables=(), every=n)
    y0 = _y0()
    out, _ = integrate(SplitLinear(), STEPPERS[name], y0, t0=0.0, dt=dt, n_snapshots=1, recorder=rec, params=params)
    expected = _poly(z, ORDERS[name]) ** n * y0
    scale = _poly(abs(z), ORDERS[name]) ** n * float(jnp.max(jnp.abs(y0)))
    defect = float(jnp.max(jnp.abs(out - expected)))
    n_ops = n * (8 * STAGES[name] + 8)
    assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"{name}_integrate_R^n")


@pytest.mark.parametrize("name", NAMES)
def test_integrate_matches_step_loop(name):
    """``integrate`` (t advanced by dt per step) equals a Python loop of steps on a time-dependent model.

    Round-off: ``scale = max |y_N|``, ``n_ops = N (8 s + 8)`` with ``N = 3 x 4``.
    """
    n_snap, every, dt = 3, 4, 0.05
    rec = SnapshotRecorder(observables=(), every=every)
    stepper = STEPPERS[name]
    y0 = _y0()
    out, _ = jax.jit(
        lambda y: integrate(Forced(), stepper, y, t0=0.1, dt=dt, n_snapshots=n_snap, recorder=rec, params=FORCED_PARAMS)
    )(y0)
    s, t = y0, jnp.asarray(0.1)
    for _ in range(n_snap * every):
        s, _ = stepper.step(Forced(), s, None, t, dt, FORCED_PARAMS)
        t = t + dt
    n_ops = n_snap * every * (8 * STAGES[name] + 8)
    assert_array_roundoff(out, s, n_ops=n_ops, dtype="float64", label=f"{name}_integrate_loop")


@pytest.mark.parametrize("name", NAMES)
def test_integrate_float32_preserved(name):
    """Through ``integrate`` a float32 state stays float32 (the model casts t to the state dtype)."""
    params = {
        "k": jnp.asarray(0.8, jnp.float32),
        "w": jnp.asarray(3.0, jnp.float32),
        "a": jnp.asarray(0.4, jnp.float32),
    }
    rec = SnapshotRecorder(observables=(), every=5)
    y0 = _y0(dtype=jnp.float32)
    out, _ = integrate(Forced(), STEPPERS[name], y0, t0=0.0, dt=0.1, n_snapshots=2, recorder=rec, params=params)
    assert out.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out)))
