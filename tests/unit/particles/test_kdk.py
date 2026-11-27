"""cfdlab.particles.kdk: predictor kick-drift-kick stepper (contract section 3.2).

Laws checked: hand values of one step with a velocity-dependent force and an auxiliary rate (all
values dyadic); the trapezoidal kick of a time-dependent force; equivalence with velocity Verlet
(Swope, Andersen, Berens and Wilson 1982) on the harmonic oscillator with a position-only force,
bitwise against Phase 02 ``cfdlab.time.symplectic.VelocityVerlet``; conservation of angular
momentum ``L = sum m x x v`` to round-off for a central pairwise force, including a
velocity-dependent central damping (kicks of central pair forces leave ``L`` unchanged and the drift
adds ``dt v x v = 0``; contract section 3.2); second-order convergence on the damped oscillator
(velocity-dependent force, predictor ``v* = v + dt a``); ``TypeError`` for a model that is not a
``KDKModel``; plus the unit-test checklist (structure, shapes and dtypes, vmap, jit versus eager,
float32 preserved, ``check_grads``, no retracing, integer time arguments, driven by
``cfdlab.time.integrate``). No reference-registry key is used (all values derived). PredictorKDK
has no fields, so section 2.2 lists no ValueError rule for it.
"""

import dataclasses
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, SnapshotRecorder, SolverMetadata
from cfdlab.particles.cell_list import CellListSpec, NeighbourList, brute_force_neighbours, check_overflow
from cfdlab.particles.container import ParticleContainer, add_particles, empty_container
from cfdlab.particles.kdk import KDKModel, KDKState, PredictorKDK
from cfdlab.testing.tolerances import assert_convergence_order, assert_roundoff
from cfdlab.time.integrate import integrate
from cfdlab.time.symplectic import VelocityVerlet

pytestmark = pytest.mark.unit

_META = SolverMetadata(
    key="test.kdk_local",
    family="toy",
    equations="local",
    ad_modes=frozenset({"jvp", "vjp_unrolled"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)

KDK = PredictorKDK()
# Round-off operation count of one KDK step on the scalar test models (kick, drift, predictor,
# one right-hand side, auxiliary update, kick).
STEP_OPS = 32
# Flops of one pair interaction of PairModel (difference, norm, spring, damping, two kicks).
PAIR_OPS = 40


class Damped(AbstractModel[tuple]):
    """Final test model. ``x' = v``, ``v' = -w^2 x - c v + f t``, ``aux' = x``; state ``(x, v, aux)``."""

    metadata: ClassVar[SolverMetadata] = _META

    def split_state(self, s):
        """Return ``(x, v, aux)``."""
        return s[0], s[1], s[2]

    def merge_state(self, x, v, aux, like):
        """Return ``(x, v, aux)``."""
        return x, v, aux

    def explicit_rhs(self, s, t, params):
        """Return ``(v, -w^2 x - c v + f t, x)``."""
        x, v, _ = s
        a = -(params["w"] ** 2) * x - params["c"] * v + params["f"] * t
        return v, a, x

    def implicit_rhs(self, s, t, params):
        """Return zeros (both parts are advanced explicitly)."""
        return jax.tree.map(jnp.zeros_like, s)

    def max_stable_dt(self, s, params):
        """Return the undamped Verlet bound ``2/w``."""
        return 2.0 / params["w"]

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s[0].dtype)

    def ops_per_step(self) -> int:
        """Return the operation count of one right-hand side."""
        return 8


class HarmonicKDK(AbstractModel[tuple]):
    """Final test model. ``x' = v``, ``v' = -w^2 x``, ``aux' = 0`` (position-only force)."""

    metadata: ClassVar[SolverMetadata] = _META

    def split_state(self, s):
        """Return ``(x, v, aux)``."""
        return s[0], s[1], s[2]

    def merge_state(self, x, v, aux, like):
        """Return ``(x, v, aux)``."""
        return x, v, aux

    def explicit_rhs(self, s, t, params):
        """Return ``(v, -w^2 x, 0)``."""
        x, v, aux = s
        return v, -(params["w"] ** 2) * x, jnp.zeros_like(aux)

    def implicit_rhs(self, s, t, params):
        """Return zeros."""
        return jax.tree.map(jnp.zeros_like, s)

    def max_stable_dt(self, s, params):
        """Return ``2/w``."""
        return 2.0 / params["w"]

    def conserved_totals(self, s):
        """Return an empty array."""
        return jnp.zeros((0,), s[0].dtype)

    def ops_per_step(self) -> int:
        """Return the operation count of one right-hand side."""
        return 4


class HarmonicVV(AbstractModel[tuple]):
    """Final test model. ``q' = p``, ``p' = -w^2 q`` for Phase 02 ``VelocityVerlet``."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return ``(p, -w^2 q)``."""
        q, p = s
        return p, -(params["w"] ** 2) * q

    def implicit_rhs(self, s, t, params):
        """Return zeros."""
        return jax.tree.map(jnp.zeros_like, s)

    def max_stable_dt(self, s, params):
        """Return ``2/w``."""
        return 2.0 / params["w"]

    def conserved_totals(self, s):
        """Return an empty array."""
        return jnp.zeros((0,), s[0].dtype)

    def ops_per_step(self) -> int:
        """Return the operation count of one right-hand side."""
        return 4


class PairState(eqx.Module):
    """Test particle state: positions, velocities, an auxiliary field and fixed masses."""

    x: jax.Array
    v: jax.Array
    aux: jax.Array
    mass: jax.Array


class PairModel(AbstractModel[PairState]):
    """Final test model. Dense central pair force with velocity-dependent central damping.

    ``F_ij = (-k (r_ij - r0) - c v_ij . e_ij) e_ij``, ``e_ij = x_ij / r_ij``, ``a_i = sum_j F_ij / m_i``,
    ``aux_i' = sum_j v_ij . e_ij``. Every pair force is parallel to ``x_ij`` (central).
    """

    metadata: ClassVar[SolverMetadata] = _META

    def split_state(self, s):
        """Return ``(x, v, aux)``."""
        return s.x, s.v, s.aux

    def merge_state(self, x, v, aux, like):
        """Return ``like`` with ``x``, ``v`` and ``aux`` replaced (masses carried over)."""
        return PairState(x=x, v=v, aux=aux, mass=like.mass)

    def explicit_rhs(self, s, t, params):
        """Return the tendency ``(v, a, aux', 0)``."""
        n = s.x.shape[0]
        xij = s.x[:, None, :] - s.x[None, :, :]
        vij = s.v[:, None, :] - s.v[None, :, :]
        off = ~jnp.eye(n, dtype=bool)
        r2 = jnp.sum(xij**2, axis=-1)
        r = jnp.sqrt(jnp.where(off, r2, 1.0))
        e = xij / r[..., None]
        ve = jnp.sum(vij * e, axis=-1)
        mag = jnp.where(off, -params["k"] * (r - params["r0"]) - params["c"] * ve, 0.0)
        a = jnp.sum(mag[..., None] * e, axis=1) / s.mass[:, None]
        daux = jnp.sum(jnp.where(off, ve, 0.0), axis=1)
        return PairState(x=s.v, v=a, aux=daux, mass=jnp.zeros_like(s.mass))

    def implicit_rhs(self, s, t, params):
        """Return zeros."""
        return jax.tree.map(jnp.zeros_like, s)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0, s.x.dtype)

    def conserved_totals(self, s):
        """Return the angular momentum ``sum m (x v_y - y v_x)``."""
        return jnp.sum(s.mass * (s.x[:, 0] * s.v[:, 1] - s.x[:, 1] * s.v[:, 0]))[None]

    def ops_per_step(self) -> int:
        """Return ``PAIR_OPS n^2`` for the three-particle test state."""
        return PAIR_OPS * 9


PAIR_PARAMS = {"k": jnp.asarray(20.0), "r0": jnp.asarray(0.5), "c": jnp.asarray(0.7)}


def _pair_state(dtype=jnp.float64):
    """Three particles off the origin with unequal masses and a net spin."""
    return PairState(
        x=jnp.asarray([[1.0, 0.3], [1.6, 0.4], [1.2, 0.9]], dtype),
        v=jnp.asarray([[0.1, -0.4], [-0.3, 0.5], [0.2, 0.1]], dtype),
        aux=jnp.asarray([1.0, 1.1, 0.9], dtype),
        mass=jnp.asarray([1.0, 2.0, 1.5], dtype),
    )


def _params(w=2.0, c=1.0, f=0.0, dtype=jnp.float64):
    return {"w": jnp.asarray(w, dtype), "c": jnp.asarray(c, dtype), "f": jnp.asarray(f, dtype)}


def _step(model, s, t, dt, params):
    ss = KDK.init(model, s, t, dt, params)
    return KDK.step(model, s, ss, t, dt, params)


def _max_abs(a):
    return max(float(jnp.max(jnp.abs(x))) for x in jax.tree.leaves(a))


def _max_abs_diff(a, b):
    return max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def _scalar_state(x0, v0, aux0, dtype=jnp.float64):
    return jnp.asarray([x0], dtype), jnp.asarray([v0], dtype), jnp.asarray([aux0], dtype)


def test_is_final_stepper_with_classvar_order():
    """Contract section 3.2: PredictorKDK implements AbstractTimeStepper, has no fields and ClassVar order 2."""
    assert isinstance(KDK, AbstractTimeStepper)
    assert dataclasses.fields(KDK) == ()
    assert type(KDK).order == 2
    assert "order" not in vars(KDK)
    assert [f.name for f in dataclasses.fields(KDKState)] == ["acceleration"]


def test_kdk_model_protocol_is_structural():
    """KDKModel is a runtime-checkable structural Protocol: split/merge models match, others do not."""
    assert isinstance(Damped(), KDKModel)
    assert isinstance(PairModel(), KDKModel)
    assert not isinstance(HarmonicVV(), KDKModel)


@pytest.mark.parametrize("method", ["init", "step"])
def test_non_kdk_model_raises_type_error(method):
    """Contract section 3.2: a model without split_state/merge_state raises TypeError naming KDKModel."""
    s = (jnp.asarray([1.0]), jnp.asarray([0.0]))
    params = {"w": jnp.asarray(1.0)}
    calls = {
        "init": lambda: KDK.init(HarmonicVV(), s, 0.0, 0.1, params),
        "step": lambda: KDK.step(HarmonicVV(), s, KDKState(acceleration=s[1]), 0.0, 0.1, params),
    }
    with pytest.raises(TypeError, match="KDKModel"):
        calls[method]()


def test_init_caches_acceleration():
    """``init`` returns ``KDKState(acceleration = dv/dt(s0, t0))`` (first-same-as-last cache)."""
    s = _scalar_state(1.0, 0.5, 0.0)
    params = _params(w=2.0, c=1.0, f=3.0)
    ss = KDK.init(Damped(), s, 0.25, 0.1, params)
    assert isinstance(ss, KDKState)
    # a = -4 x - v + 3 t = -4 - 0.5 + 0.75 = -3.75 (dyadic).
    assert_roundoff(float(ss.acceleration[0]) + 3.75, scale=4.0, n_ops=STEP_OPS, dtype="float64", label="kdk_init")


def test_hand_values_damped_step():
    """One predictor-KDK step on x' = v, v' = -w^2 x - c v, aux' = x, hand computed (section 3.2).

    From ``(x, v, aux) = (1, 0, 1/2)``, ``w = 2``, ``c = 1``, ``dt = 1/4``: ``a0 = -4``,
    ``v_half = -1/2``, ``x1 = 7/8``, predictor ``v* = -1``, ``a1 = -4 (7/8) + 1 = -5/2``,
    ``v1 = -1/2 - 5/16 = -13/16``, ``aux1 = 1/2 + 7/32 = 23/32``. All values are dyadic, so the
    step is exact up to round-off (scale 4, ``n_ops = STEP_OPS``).
    """
    (x1, v1, aux1), ss = _step(Damped(), _scalar_state(1.0, 0.0, 0.5), 0.0, 0.25, _params())
    for label, got, expected in (
        ("x1", x1, 0.875),
        ("v1", v1, -0.8125),
        ("aux1", aux1, 0.71875),
        ("a1", ss.acceleration, -2.5),
    ):
        assert_roundoff(float(got[0]) - expected, scale=4.0, n_ops=STEP_OPS, dtype="float64", label=f"kdk_{label}")


def test_time_dependent_kick_is_trapezoidal():
    """For v' = f t the kicks use a(t) and a(t + dt): ``v1 = v0 + (dt/2)(t + t + dt) f`` (trapezoidal rule).

    ``t = 1``, ``dt = 1/2``, ``f = 1``, from rest: ``v_half = 1/4``, ``x1 = 1/8``, ``v1 = 5/8``,
    ``aux1 = dt x1 = 1/16`` (the auxiliary rate is evaluated at the new state and time).
    """
    (x1, v1, aux1), ss = _step(Damped(), _scalar_state(0.0, 0.0, 0.0), 1.0, 0.5, _params(w=0.0, c=0.0, f=1.0))
    for label, got, expected in (
        ("x1", x1, 0.125),
        ("v1", v1, 0.625),
        ("aux1", aux1, 0.0625),
        ("a1", ss.acceleration, 1.5),
    ):
        assert_roundoff(float(got[0]) - expected, scale=2.0, n_ops=STEP_OPS, dtype="float64", label=f"kdk_t_{label}")


@pytest.mark.parametrize("dt", [0.05, 0.3, 1.1])
def test_bitwise_velocity_verlet_on_position_only_force(dt):
    """With a position-only force predictor KDK is velocity Verlet (Swope et al. 1982), bit for bit.

    Twenty steps on ``x'' = -w^2 x`` (``w = 1.3``, five initial states) against Phase 02
    ``VelocityVerlet`` on ``(q, p)``: positions, velocities and cached accelerations are identical
    arrays (no tolerance: the two steppers perform the same floating-point operations).
    """
    params = {"w": jnp.asarray(1.3)}
    x0 = jnp.linspace(-1.0, 1.0, 5)
    v0 = jnp.linspace(0.5, -0.3, 5)
    s, ss = (x0, v0, jnp.zeros_like(x0)), None
    q, vv = (x0, v0), None
    ss = KDK.init(HarmonicKDK(), s, 0.0, dt, params)
    vv = VelocityVerlet().init(HarmonicVV(), q, 0.0, dt, params)
    t = 0.0
    for _ in range(20):
        s, ss = KDK.step(HarmonicKDK(), s, ss, t, dt, params)
        q, vv = VelocityVerlet().step(HarmonicVV(), q, vv, t, dt, params)
        t = t + dt
    assert np.array_equal(np.asarray(s[0]), np.asarray(q[0]))
    assert np.array_equal(np.asarray(s[1]), np.asarray(q[1]))
    assert np.array_equal(np.asarray(ss.acceleration), np.asarray(vv.acceleration))
    assert np.count_nonzero(np.asarray(s[0])) == 5


def _angular_terms(s):
    """Return the summed magnitude ``sum m (|x v_y| + |y v_x|)`` of the terms of ``L`` (section 2.2 scale rule)."""
    return float(jnp.sum(s.mass * (jnp.abs(s.x[:, 0] * s.v[:, 1]) + jnp.abs(s.x[:, 1] * s.v[:, 0]))))


@pytest.mark.parametrize("c", [0.0, 0.7], ids=["conservative", "damped"])
def test_angular_momentum_central_pair_force(c):
    """Kicks of central pair forces and the drift ``dt v x v = 0`` conserve ``L = sum m x x v`` (section 3.2).

    Three particles, spring plus (for ``c > 0``) velocity-dependent central damping, 200 steps of
    ``dt = 0.01``. Round-off: scale ``max(sum m |x v_y| + |y v_x|)`` over the initial and final
    states, ``n_ops = n_steps ops_per_step``. Also linear momentum is checked (pairwise antisymmetric
    forces) and the state must have moved (the auxiliary field and the masses: masses carried
    unchanged through ``merge_state``).
    """
    model, params, n = PairModel(), {**PAIR_PARAMS, "c": jnp.asarray(c)}, 200
    s0 = _pair_state()
    s, ss, t = s0, KDK.init(model, s0, 0.0, 0.01, params), 0.0
    step = jax.jit(lambda s, ss, t: KDK.step(model, s, ss, t, 0.01, params))
    for _ in range(n):
        s, ss = step(s, ss, t)
        t += 0.01
    l0, l1 = float(model.conserved_totals(s0)[0]), float(model.conserved_totals(s)[0])
    scale = max(_angular_terms(s0), _angular_terms(s))
    n_ops = n * model.ops_per_step()
    assert_roundoff(l1 - l0, scale=scale, n_ops=n_ops, dtype="float64", label=f"kdk_L_{'damped' if c else 'cons'}")
    p0, p1 = jnp.sum(s0.mass[:, None] * s0.v, 0), jnp.sum(s.mass[:, None] * s.v, 0)
    p_scale = max(
        float(jnp.sum(s0.mass * jnp.max(jnp.abs(s0.v), 1))), float(jnp.sum(s.mass * jnp.max(jnp.abs(s.v), 1)))
    )
    assert_roundoff(_max_abs(p1 - p0), scale=p_scale, n_ops=n_ops, dtype="float64", label="kdk_P_pair")
    assert np.array_equal(np.asarray(s.mass), np.asarray(s0.mass))
    assert _max_abs_diff(s.x, s0.x) > 0.1


def _damped_exact(t, w, c):
    """Exact ``(x, v)`` of ``x'' = -w^2 x - c x'`` from ``(1, 0)`` (underdamped, ``Omega^2 = w^2 - c^2/4``)."""
    om = np.sqrt(w**2 - c**2 / 4.0)
    decay = np.exp(-c * t / 2.0)
    x = decay * (np.cos(om * t) + c / (2.0 * om) * np.sin(om * t))
    v = -(w**2) / om * decay * np.sin(om * t)
    return x, v


def test_second_order_with_velocity_dependent_force():
    """Predictor KDK is second order on the damped oscillator (velocity-dependent force, section 3.2).

    The predictor ``v* = v + dt a`` makes the force error ``O(dt^2)`` per evaluation, so the local
    error is ``O(dt^3)`` and the global error at ``T = 2`` is ``O(dt^2)`` (``w = 2``, ``c = 1/2``,
    ``n = 20, 40, 80, 160``). Error: max over ``x`` and ``v`` of the absolute error, reference
    magnitude ``w``.
    """
    w, c, t_end = 2.0, 0.5, 2.0
    params = _params(w=w, c=c)
    xe, ve = _damped_exact(t_end, w, c)
    hs, errs = [], []
    for n in (20, 40, 80, 160):
        dt = t_end / n
        rec = SnapshotRecorder(observables=(), every=n)
        (x, v, _), _ = integrate(
            Damped(), KDK, _scalar_state(1.0, 0.0, 0.0), t0=0.0, dt=dt, n_snapshots=1, recorder=rec, params=params
        )
        hs.append(dt)
        errs.append(max(abs(float(x[0]) - xe), abs(float(v[0]) - ve)))
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=w, label="kdk_damped_order")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_dtype_preserved_and_jit_matches_eager(dtype):
    """float32 stays float32 and float64 stays float64 (weakly typed coefficients); jit equals eager.

    Round-off: ``scale = max |s1|``, ``n_ops = PAIR_OPS 9`` in the state dtype.
    """
    params = {key: jnp.asarray(v, dtype) for key, v in PAIR_PARAMS.items()}
    s0 = _pair_state(dtype)

    def f(s, t):
        return _step(PairModel(), s, t, 0.01, params)

    eager = f(s0, 0.2)
    jitted = jax.jit(f)(s0, 0.2)
    for leaf_e, leaf_j in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted), strict=True):
        assert leaf_e.dtype == dtype
        assert leaf_j.dtype == dtype
    assert eager[0].x.shape == s0.x.shape
    assert eager[1].acceleration.shape == s0.v.shape
    name = jnp.dtype(dtype).name
    assert_roundoff(
        _max_abs_diff(jitted, eager), scale=_max_abs(eager), n_ops=PAIR_OPS * 9, dtype=name, label=f"kdk_jit_{name}"
    )


def test_vmap_over_initial_states():
    """Mapping with vmap over a batch of initial states equals stepping each state alone (shapes kept)."""
    s0 = _pair_state()
    batch = jax.tree.map(lambda a: jnp.stack([a, 1.1 * a, 0.9 * a]), s0)

    def f(s):
        return _step(PairModel(), s, 0.2, 0.01, PAIR_PARAMS)

    out = jax.vmap(f)(batch)
    assert out[0].x.shape == (3, 3, 2)
    assert out[1].acceleration.shape == (3, 3, 2)
    for i in range(3):
        ref = f(jax.tree.map(lambda a, i=i: a[i], batch))
        got = jax.tree.map(lambda a, i=i: a[i], out)
        assert_roundoff(
            _max_abs_diff(got, ref), scale=_max_abs(ref), n_ops=PAIR_OPS * 9, dtype="float64", label="kdk_vmap"
        )


def test_check_grads_state_and_params():
    """Forward and reverse derivatives of one step w.r.t. state and params match finite differences."""

    def f(x, v, aux, k, c):
        params = {"k": k, "r0": PAIR_PARAMS["r0"], "c": c}
        s = PairState(x=x, v=v, aux=aux, mass=_pair_state().mass)
        s1, ss = _step(PairModel(), s, 0.2, 0.01, params)
        return s1.x, s1.v, s1.aux, ss.acceleration

    s0 = _pair_state()
    check_grads(f, (s0.x, s0.v, s0.aux, jnp.asarray(20.0), jnp.asarray(0.7)), order=1, modes=["fwd", "rev"])


def test_traced_dt_and_no_retrace():
    """Time arguments may be traced (ScalarLike); repeated calls with new values do not retrace."""
    params = _params(f=1.0)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(s, t, dt):
        return _step(Damped(), s, t, dt, params)[0]

    s0 = _scalar_state(0.4, -0.2, 0.1)
    a = f(s0, jnp.asarray(0.2), jnp.asarray(0.1))
    b = f(s0, jnp.asarray(0.7), jnp.asarray(0.25))
    ref, _ = _step(Damped(), s0, 0.7, 0.25, params)
    assert a[0].shape == b[0].shape
    assert_roundoff(_max_abs_diff(b, ref), scale=_max_abs(ref), n_ops=STEP_OPS, dtype="float64", label="kdk_traced")


def test_int_config_accepted():
    """Integer time arguments are accepted and give the same step as the equal floats (exact)."""
    params = _params(w=1.0, c=0.5, f=1.0)
    s0 = _scalar_state(1.0, 0.0, 0.0)
    got = _step(Damped(), s0, 0, 1, params)
    ref = _step(Damped(), s0, 0.0, 1.0, params)
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
        assert a.dtype == jnp.float64
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_integrate_matches_step_loop():
    """``integrate`` (t advanced by dt per step, cache carried) equals a Python loop of steps.

    Time-dependent damped force, 3 x 4 steps. Round-off: ``scale = max |s_N|``, ``n_ops = N STEP_OPS``.
    """
    n_snap, every, dt = 3, 4, 0.05
    params = _params(w=1.5, c=0.3, f=2.0)
    rec = SnapshotRecorder(observables=(), every=every)
    s0 = _scalar_state(0.4, -0.2, 0.3)
    out, _ = jax.jit(
        lambda s: integrate(Damped(), KDK, s, t0=0.1, dt=dt, n_snapshots=n_snap, recorder=rec, params=params)
    )(s0)
    s, t = s0, jnp.asarray(0.1)
    ss = KDK.init(Damped(), s, t, dt, params)
    for _ in range(n_snap * every):
        s, ss = KDK.step(Damped(), s, ss, t, dt, params)
        t = t + dt
    assert_roundoff(
        _max_abs_diff(out, s),
        scale=_max_abs(s),
        n_ops=n_snap * every * STEP_OPS,
        dtype="float64",
        label="kdk_integrate",
    )


class FlagState(eqx.Module):
    """Test particle state: a container plus the sticky neighbour-list overflow flag."""

    particles: ParticleContainer
    nl_overflow: jax.Array


FLAG_SPEC = CellListSpec((-2.0,), (2.0,), (False,), 0.4, 4, 1, 1)


class FlagModel(AbstractModel[FlagState]):
    """Final test model. Force-free drift; ``explicit_rhs`` builds a neighbour list (``max_neighbours = 1``).

    The tendency carries the built list's ``overflow`` in its ``nl_overflow`` leaf and copies of the
    state's other bool leaves (contract section 3.2, revision 5 sticky-flag rule).
    """

    metadata: ClassVar[SolverMetadata] = _META

    def split_state(self, s):
        """Return ``(positions, velocities, volumes)``."""
        c = s.particles
        return c.positions, c.velocities, c.volumes

    def merge_state(self, x, v, aux, like):
        """Return ``like`` with positions, velocities and volumes replaced (bool leaves carried over)."""
        c = eqx.tree_at(lambda q: (q.positions, q.velocities, q.volumes), like.particles, (x, v, aux))
        return FlagState(particles=c, nl_overflow=like.nl_overflow)

    def merge_flags(self, s, tendency):
        """Return ``s`` with ``nl_overflow`` and the container ``overflow`` OR-ed with the tendency's."""
        nl = jnp.logical_or(s.nl_overflow, tendency.nl_overflow)
        ov = jnp.logical_or(s.particles.overflow, tendency.particles.overflow)
        return eqx.tree_at(lambda q: (q.nl_overflow, q.particles.overflow), s, (nl, ov))

    def explicit_rhs(self, s, t, params):
        """Return ``(v, 0, 0)`` with ``nl_overflow`` the overflow of the list built at ``s``."""
        c = s.particles
        nl = brute_force_neighbours(c, FLAG_SPEC)
        z = jnp.zeros_like
        tc = eqx.tree_at(
            lambda q: (q.positions, q.velocities, q.volumes), c, (c.velocities, z(c.velocities), z(c.volumes))
        )
        return FlagState(particles=tc, nl_overflow=nl.overflow)

    def implicit_rhs(self, s, t, params):
        """Return zeros on inexact leaves and copies of the bool leaves."""
        return jax.tree.map(lambda a: a if a.dtype == jnp.bool_ else jnp.zeros_like(a), s)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0, s.particles.positions.dtype)

    def conserved_totals(self, s):
        """Return the total momentum."""
        return jnp.sum(s.particles.velocities * s.particles.volumes[:, None], axis=0)

    def ops_per_step(self) -> int:
        """Return a nominal count for the three-particle test state."""
        return 9


def _flag_state():
    """Three particles at -1, 0, 1 with the outer two crossing the middle one at speed 2."""
    c = add_particles(
        empty_container(3, 1, jnp.float64),
        jnp.asarray([[-1.0], [0.0], [1.0]]),
        jnp.asarray([[2.0], [0.0], [-2.0]]),
        jnp.ones(3),
        jnp.ones(3, bool),
    )
    return FlagState(particles=c, nl_overflow=jnp.zeros((), bool))


def _flag_list(s):
    return NeighbourList(idx=jnp.zeros((3, 1), jnp.int32), mask=jnp.zeros((3, 1), bool), overflow=s.nl_overflow)


@pytest.mark.parametrize("n_steps", [1, 4])
def test_sticky_overflow_flag_survives_integrate(n_steps):
    """Contract section 3.2 (revision 5): ``max_neighbours`` overflows at the second step only; flag is sticky.

    ``dt = 1/4`` and speed 2 put the outer particles at distance 1, 0.5, 0, 0.5, 1 from the middle one
    (cutoff 0.4): the middle particle has two neighbours only at step 2. After ``integrate`` over 4 steps
    ``check_overflow`` raises; after 1 step it does not (the flag is set by the overflow, not by the run).
    """
    rec = SnapshotRecorder(observables=(), every=n_steps)
    out, _ = integrate(FlagModel(), KDK, _flag_state(), t0=0.0, dt=0.25, n_snapshots=1, recorder=rec, params={})
    if n_steps == 1:
        check_overflow(_flag_list(out))
        assert not bool(out.nl_overflow)
    else:
        with pytest.raises(RuntimeError, match="neighbour list overflow"):
            check_overflow(_flag_list(out))
    assert not bool(out.particles.overflow)
