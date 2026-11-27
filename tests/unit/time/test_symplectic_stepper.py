"""cfdlab.time.symplectic: velocity Verlet (Verlet 1967; Swope, Andersen, Berens and Wilson 1982).

Laws checked: hand values of one step on the harmonic oscillator, where one step is the linear map
``M(h) = [[1 - x/2, h], [-h w^2 (1 - x/4), 1 - x/2]]`` with ``x = (h w)^2`` (``det M = 1``; Hairer,
Lubich and Wanner 2006, section I.1), and ``integrate`` reproducing ``M^n``; the stage times of the
time-dependent kick (trapezoidal rule for ``dp/dt = f(t)``); exact time reversibility of one step
(``Phi_h(q1, -p1) = (q0, -p0)`` and ``Phi_{-h} = Phi_h^{-1}``, HLW 2006 section V.1) to round-off;
symplecticity of the one-step map, ``J^T Omega J = Omega`` for its Jacobian ``J`` (HLW 2006
section VI.2, Theorem 3.4 of section VI.3) to round-off, with explicit midpoint as the negative
control; the first-same-as-last acceleration cache; separability of the test models
(``test_verlet_separability_of_test_model``, contract section 3.6); both model parts are advanced
(contract section 2.2); plus the D4 unit-test checklist (shapes and dtypes, vmap, jit versus eager,
float32 preserved, ``check_grads``, no retracing, PyTree states, driven by
``cfdlab.time.integrate``). No reference-registry key is used (all values derived). VelocityVerlet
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
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol
from cfdlab.time.explicit import RK2
from cfdlab.time.integrate import integrate
from cfdlab.time.symplectic import VelocityVerlet, VerletState

pytestmark = pytest.mark.unit

_META = SolverMetadata(
    key="test.verlet_local",
    family="toy",
    equations="local",
    ad_modes=frozenset({"jvp", "vjp_unrolled"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)

# A symplecticity defect of a non-symplectic method must exceed the round-off bound by this factor
# (a named threshold that defines "not symplectic", not an assertion tolerance).
NOT_EXACT_FACTOR = 1.0e3
# Round-off operation count of one Verlet step on the test models (two kicks, one drift, one force).
STEP_OPS = 32


def _chain_potential(q, params):
    """``V(q) = k sum (1 - cos q_i) + (c/2) sum (q_{i+1} - q_i)^2`` (pendulum chain, open ends)."""
    return params["k"] * jnp.sum(1.0 - jnp.cos(q)) + 0.5 * params["c"] * jnp.sum(jnp.diff(q) ** 2)


def _coupling_force(q, params):
    """Return ``-grad`` of the coupling part ``(c/2) sum (q_{i+1} - q_i)^2``."""
    return -jax.grad(lambda x: 0.5 * params["c"] * jnp.sum(jnp.diff(x) ** 2))(q)


class Harmonic(AbstractModel[tuple]):
    """Final test model. ``q' = p``, ``p' = -w^2 q`` with ``w = params["w"]`` (separable)."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return ``(p, -w^2 q)``."""
        q, p = s
        return p, -(params["w"] ** 2) * q

    def implicit_rhs(self, s, t, params):
        """Return zeros (contract section 3.6)."""
        return jax.tree.map(jnp.zeros_like, s)

    def max_stable_dt(self, s, params):
        """Return the Verlet stability limit ``2/w``."""
        return 2.0 / params["w"]

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved exactly."""
        return jnp.zeros((0,), s[0].dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 4


class Chain(AbstractModel[tuple]):
    """Final test model. ``q' = p/m``, ``p' = -grad V(q)`` (nonlinear pendulum chain, separable)."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return ``(p/m, -grad V(q))``."""
        q, p = s
        return p / params["m"], -jax.grad(_chain_potential)(q, params)

    def implicit_rhs(self, s, t, params):
        """Return zeros (contract section 3.6)."""
        return jax.tree.map(jnp.zeros_like, s)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0, s[0].dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved exactly."""
        return jnp.zeros((0,), s[0].dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 16


class ChainSplit(AbstractModel[tuple]):
    """Final test model. ``Chain`` with the coupling force moved to ``implicit_rhs``."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return ``(p/m, -k sin q)``."""
        q, p = s
        return p / params["m"], -params["k"] * jnp.sin(q)

    def implicit_rhs(self, s, t, params):
        """Return ``(0, coupling force)`` (advanced explicitly by Verlet)."""
        q, p = s
        return jnp.zeros_like(p), _coupling_force(q, params)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0, s[0].dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved exactly."""
        return jnp.zeros((0,), s[0].dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 16


class Forcing(AbstractModel[tuple]):
    """Final test model. ``q' = p``, ``p' = t`` (state-independent, time-dependent force)."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return ``(p, t)``."""
        q, p = s
        return p, jnp.full_like(q, jnp.asarray(t, q.dtype))

    def implicit_rhs(self, s, t, params):
        """Return zeros (contract section 3.6)."""
        return jax.tree.map(jnp.zeros_like, s)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(jnp.inf, s[0].dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved exactly."""
        return jnp.zeros((0,), s[0].dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 2


class TreeHarmonic(AbstractModel[tuple]):
    """Final test model. Leafwise harmonic oscillator on dict PyTree positions and momenta."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return ``(p, -w^2 q)`` leafwise."""
        q, p = s
        return p, jax.tree.map(lambda x: -(params["w"] ** 2) * x, q)

    def implicit_rhs(self, s, t, params):
        """Return zeros (contract section 3.6)."""
        return jax.tree.map(jnp.zeros_like, s)

    def max_stable_dt(self, s, params):
        """Return the Verlet stability limit ``2/w``."""
        return 2.0 / params["w"]

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved exactly."""
        return jnp.zeros((0,))

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 4


CHAIN_PARAMS = {"m": jnp.asarray(1.3), "k": jnp.asarray(0.9), "c": jnp.asarray(0.6)}
VERLET = VelocityVerlet()


def _chain_state(dtype=jnp.float64):
    q = jnp.asarray([0.3, -0.7, 1.1, 0.2], dtype)
    p = jnp.asarray([0.5, 0.1, -0.4, 0.8], dtype)
    return q, p


def _step(model, s, t, dt, params, stepper=VERLET):
    ss = stepper.init(model, s, t, dt, params)
    return stepper.step(model, s, ss, t, dt, params)


def _verlet_matrix(h, w):
    """One-step matrix of velocity Verlet on ``q' = p``, ``p' = -w^2 q`` (hand derived)."""
    x = (h * w) ** 2
    return np.asarray([[1.0 - x / 2.0, h], [-h * w**2 * (1.0 - x / 4.0), 1.0 - x / 2.0]])


def _max_abs_diff(a, b):
    return max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def _max_abs(a):
    return max(float(jnp.max(jnp.abs(x))) for x in jax.tree.leaves(a))


def test_is_final_stepper_with_classvar_order():
    """Contract section 3.6: VelocityVerlet implements AbstractTimeStepper, has no fields and ClassVar order 2."""
    assert isinstance(VERLET, AbstractTimeStepper)
    assert dataclasses.fields(VERLET) == ()
    assert type(VERLET).order == 2
    assert "order" not in vars(VERLET)
    assert [f.name for f in dataclasses.fields(VerletState)] == ["acceleration"]


@pytest.mark.parametrize("model_name", ["Harmonic", "Chain", "ChainSplit"])
def test_verlet_separability_of_test_model(model_name):
    """Contract section 3.6 precondition: dq/dt depends only on p and dp/dt only on q (block Jacobian check).

    With ``L = explicit_rhs + implicit_rhs``, the blocks ``d(dq/dt)/dq`` and ``d(dp/dt)/dp`` are
    exactly zero, and the coupling blocks are not (so the check is not vacuous).
    """
    model = {"Harmonic": Harmonic(), "Chain": Chain(), "ChainSplit": ChainSplit()}[model_name]
    params = {"w": jnp.asarray(1.7), **CHAIN_PARAMS}
    q0, p0 = _chain_state()

    def rhs(q, p):
        e = model.explicit_rhs((q, p), 0.0, params)
        i = model.implicit_rhs((q, p), 0.0, params)
        return e[0] + i[0], e[1] + i[1]

    (dv_dq, dv_dp), (da_dq, da_dp) = jax.jacfwd(rhs, argnums=(0, 1))(q0, p0)
    assert np.count_nonzero(np.asarray(dv_dq)) == 0
    assert np.count_nonzero(np.asarray(da_dp)) == 0
    assert np.count_nonzero(np.asarray(dv_dp)) > 0
    assert np.count_nonzero(np.asarray(da_dq)) > 0


def test_init_caches_acceleration():
    """``init`` returns ``VerletState(acceleration = dp/dt(q0))`` (first-same-as-last cache, section 3.6)."""
    s = _chain_state()
    ss = VERLET.init(Chain(), s, 0.0, 0.1, CHAIN_PARAMS)
    assert isinstance(ss, VerletState)
    ref = Chain().explicit_rhs(s, 0.0, CHAIN_PARAMS)[1]
    assert_array_roundoff(ss.acceleration, ref, n_ops=STEP_OPS, dtype="float64", label="verlet_init_accel")


def test_hand_values_harmonic_step():
    """One step on q' = p, p' = -w^2 q from (1, 0), w = 2, h = 1/4 (h w = 1/2), hand computed.

    ``p_half = -h w^2/2 = -1/2``, ``q1 = 1 + h p_half = 7/8``, ``a1 = -w^2 q1 = -7/2``,
    ``p1 = p_half + h a1/2 = -15/16``. All values are dyadic, so the step is exact up to round-off
    (scale 4, ``n_ops = STEP_OPS``).
    """
    params = {"w": jnp.asarray(2.0)}
    (q1, p1), ss = _step(Harmonic(), (jnp.asarray([1.0]), jnp.asarray([0.0])), 0.0, 0.25, params)
    for label, got, expected in (("q1", q1, 0.875), ("p1", p1, -0.9375), ("a1", ss.acceleration, -3.5)):
        assert_roundoff(float(got[0]) - expected, scale=4.0, n_ops=STEP_OPS, dtype="float64", label=f"verlet_{label}")


@pytest.mark.parametrize("h", [0.05, 0.3, 1.1])
def test_one_step_equals_closed_form_matrix(h):
    """One step on the harmonic oscillator is the linear map M(h) with det M = 1 (HLW 2006, section I.1).

    ``M = [[1 - x/2, h], [-h w^2 (1 - x/4), 1 - x/2]]``, ``x = (h w)^2``, ``w = 1.3``, applied to
    five initial states. Round-off: ``scale = max |M| max |z0|``, ``n_ops = STEP_OPS``.
    """
    w = 1.3
    params = {"w": jnp.asarray(w)}
    q0 = jnp.linspace(-1.0, 1.0, 5)
    p0 = jnp.linspace(0.5, -0.3, 5)
    (q1, p1), _ = _step(Harmonic(), (q0, p0), 0.0, h, params)
    m = _verlet_matrix(h, w)
    assert_roundoff(
        np.linalg.det(m) - 1.0,
        scale=1.0 + float(np.max(np.abs(m))) ** 2,
        n_ops=4,
        dtype="float64",
        label=f"verlet_det_h{h}",
    )
    expected = m @ np.stack([np.asarray(q0), np.asarray(p0)])
    scale = float(np.max(np.abs(m))) * _max_abs((q0, p0))
    defect = max(
        float(np.max(np.abs(np.asarray(q1) - expected[0]))), float(np.max(np.abs(np.asarray(p1) - expected[1])))
    )
    assert_roundoff(defect, scale=scale, n_ops=STEP_OPS, dtype="float64", label=f"verlet_matrix_h{h}")


def test_stage_times_trapezoidal_kick():
    """On q' = p, p' = t the kicks use the force at t and t + dt (Strang splitting, Swope et al. 1982).

    Hand derived: ``p1 = p0 + dt (t + (t + dt))/2`` (trapezoidal rule) and
    ``q1 = q0 + dt (p0 + dt t/2)``; ``t = 0.7``, ``dt = 0.25``, ``(q0, p0) = (0.4, -0.2)``.
    Round-off: scale 1, ``n_ops = STEP_OPS``.
    """
    t, dt, q0, p0 = 0.7, 0.25, 0.4, -0.2
    (q1, p1), ss = _step(Forcing(), (jnp.asarray([q0]), jnp.asarray([p0])), t, dt, {})
    assert_roundoff(
        float(p1[0]) - (p0 + dt * (2.0 * t + dt) / 2.0),
        scale=1.0,
        n_ops=STEP_OPS,
        dtype="float64",
        label="verlet_kick_times",
    )
    assert_roundoff(
        float(q1[0]) - (q0 + dt * (p0 + dt * t / 2.0)), scale=1.0, n_ops=STEP_OPS, dtype="float64", label="verlet_drift"
    )
    assert_roundoff(
        float(ss.acceleration[0]) - (t + dt), scale=1.0, n_ops=STEP_OPS, dtype="float64", label="verlet_accel_time"
    )


def test_step_returns_fsal_acceleration():
    """The returned stepper state holds dp/dt at the new position, so the next step needs one new force.

    Two steps through the cache equal two steps that re-initialize the cache from the state.
    Round-off: ``scale = max |s|``, ``n_ops = 2 STEP_OPS``.
    """
    model, s0, dt = Chain(), _chain_state(), 0.2
    s1, ss1 = _step(model, s0, 0.0, dt, CHAIN_PARAMS)
    ref = model.explicit_rhs(s1, dt, CHAIN_PARAMS)[1]
    assert_array_roundoff(ss1.acceleration, ref, n_ops=STEP_OPS, dtype="float64", label="verlet_fsal")
    s2_cached, _ = VERLET.step(model, s1, ss1, dt, dt, CHAIN_PARAMS)
    s2_fresh, _ = _step(model, s1, dt, dt, CHAIN_PARAMS)
    defect = _max_abs_diff(s2_cached, s2_fresh)
    assert_roundoff(defect, scale=_max_abs(s2_fresh), n_ops=2 * STEP_OPS, dtype="float64", label="verlet_fsal_steps")


@pytest.mark.parametrize("dt", [0.05, 0.4])
def test_one_step_time_reversible(dt):
    """Velocity Verlet is symmetric and rho-reversible (HLW 2006, sections V.1 and V.2).

    On the nonlinear chain: ``Phi_h(q1, -p1) = (q0, -p0)`` (momentum flip) and
    ``Phi_{-h}(Phi_h(z0)) = z0`` (adjoint equals inverse), both to round-off with
    ``scale = max |z0|``, ``n_ops = 2 STEP_OPS``.
    """
    model, (q0, p0) = Chain(), _chain_state()
    (q1, p1), _ = _step(model, (q0, p0), 0.0, dt, CHAIN_PARAMS)
    (qb, pb), _ = _step(model, (q1, -p1), 0.0, dt, CHAIN_PARAMS)
    flip = _max_abs_diff((qb, -pb), (q0, p0))
    assert_roundoff(flip, scale=_max_abs((q0, p0)), n_ops=2 * STEP_OPS, dtype="float64", label=f"verlet_flip_dt{dt}")
    (qa, pa), _ = _step(model, (q1, p1), dt, -dt, CHAIN_PARAMS)
    adj = _max_abs_diff((qa, pa), (q0, p0))
    assert_roundoff(adj, scale=_max_abs((q0, p0)), n_ops=2 * STEP_OPS, dtype="float64", label=f"verlet_adjoint_dt{dt}")


def _flat_step_map(stepper, model, dt, params):
    """Return ``z -> Phi_h(z)`` on ``z = concat(q, p)`` with the stepper state built from ``z``."""

    def phi(z):
        d = z.shape[0] // 2
        (q1, p1), _ = _step(model, (z[:d], z[d:]), 0.0, dt, params, stepper=stepper)
        return jnp.concatenate([q1, p1])

    return phi


def _symplecticity_defect(stepper, dt):
    z0 = jnp.concatenate(_chain_state())
    jac = jax.jacfwd(_flat_step_map(stepper, Chain(), dt, CHAIN_PARAMS))(z0)
    d = z0.shape[0] // 2
    eye = jnp.eye(d)
    omega = jnp.block([[jnp.zeros((d, d)), eye], [-eye, jnp.zeros((d, d))]])
    defect = float(jnp.max(jnp.abs(jac.T @ omega @ jac - omega)))
    scale = 2 * d * float(jnp.max(jnp.abs(jac))) ** 2
    return defect, scale, jac


@pytest.mark.parametrize("dt", [0.05, 0.4])
def test_one_step_map_is_symplectic(dt):
    """The Jacobian J of the one-step map satisfies J^T Omega J = Omega (HLW 2006, Theorem VI.3.4).

    Nonlinear pendulum chain (d = 4), J by forward-mode AD. Round-off: ``scale = 2 d max |J|^2``,
    ``n_ops = 4 STEP_OPS`` (the products in ``J^T Omega J`` and the chain rule through one step).
    Also ``det J = 1`` (volume preservation) at the same tolerance.
    """
    defect, scale, jac = _symplecticity_defect(VERLET, dt)
    assert_roundoff(defect, scale=scale, n_ops=4 * STEP_OPS, dtype="float64", label=f"verlet_symplectic_dt{dt}")
    det = float(jnp.linalg.det(jac))
    assert_roundoff(det - 1.0, scale=scale, n_ops=4 * STEP_OPS, dtype="float64", label=f"verlet_det_dt{dt}")


def test_explicit_midpoint_is_not_symplectic():
    """Negative control: explicit midpoint (RK2) violates J^T Omega J = Omega by far more than round-off."""
    defect, scale, _ = _symplecticity_defect(RK2(), 0.4)
    assert defect > NOT_EXACT_FACTOR * roundoff_atol(4 * STEP_OPS, scale, "float64")


def test_both_parts_advanced():
    """The stepper advances ``explicit_rhs + implicit_rhs`` (contract section 2.2) on the nonlinear chain.

    Moving the coupling force into ``implicit_rhs`` gives the same step. Round-off:
    ``scale = max |z1|``, ``n_ops = STEP_OPS``.
    """
    s0 = _chain_state()
    split, ss_split = _step(ChainSplit(), s0, 0.0, 0.3, CHAIN_PARAMS)
    combined, ss_comb = _step(Chain(), s0, 0.0, 0.3, CHAIN_PARAMS)
    defect = _max_abs_diff((split, ss_split.acceleration), (combined, ss_comb.acceleration))
    assert_roundoff(defect, scale=_max_abs(combined), n_ops=STEP_OPS, dtype="float64", label="verlet_parts")


def test_pytree_state():
    """Dict PyTree positions and momenta are advanced leafwise, identically to each leaf alone (contract 2.2)."""
    params = {"w": jnp.asarray(1.4)}
    q = {"a": jnp.linspace(0.0, 1.0, 4), "b": (jnp.full((2, 3), 2.0),)}
    p = {"a": jnp.linspace(1.0, -1.0, 4), "b": (jnp.full((2, 3), -0.5),)}
    (q1, p1), ss = _step(TreeHarmonic(), (q, p), 0.0, 0.1, params)
    assert jax.tree.structure(q1) == jax.tree.structure(q)
    assert jax.tree.structure(p1) == jax.tree.structure(p)
    assert jax.tree.structure(ss.acceleration) == jax.tree.structure(q)
    for qo, po, qi, pi in zip(
        jax.tree.leaves(q1), jax.tree.leaves(p1), jax.tree.leaves(q), jax.tree.leaves(p), strict=True
    ):
        (qr, pr), _ = _step(Harmonic(), (qi, pi), 0.0, 0.1, params)
        assert qo.shape == qi.shape
        defect = _max_abs_diff((qo, po), (qr, pr))
        assert_roundoff(defect, scale=_max_abs((qr, pr)), n_ops=STEP_OPS, dtype="float64", label="verlet_tree")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_dtype_preserved_and_jit_matches_eager(dtype):
    """float32 stays float32 and float64 stays float64 (weakly typed coefficients); jit equals eager.

    Round-off: ``scale = max |z1|``, ``n_ops = STEP_OPS`` in the state dtype.
    """
    params = {key: jnp.asarray(v, dtype) for key, v in CHAIN_PARAMS.items()}
    s0 = _chain_state(dtype)

    def f(s, t):
        ss = VERLET.init(Chain(), s, t, 0.1, params)
        return VERLET.step(Chain(), s, ss, t, 0.1, params)

    eager = f(s0, 0.2)
    jitted = jax.jit(f)(s0, 0.2)
    for leaf_e, leaf_j, leaf_0 in zip(
        jax.tree.leaves(eager), jax.tree.leaves(jitted), jax.tree.leaves((s0, s0[0])), strict=True
    ):
        assert leaf_e.dtype == dtype
        assert leaf_j.dtype == dtype
        assert leaf_e.shape == leaf_0.shape
    name = jnp.dtype(dtype).name
    defect = _max_abs_diff(jitted, eager)
    assert_roundoff(defect, scale=_max_abs(eager), n_ops=STEP_OPS, dtype=name, label=f"verlet_jit_{name}")


def test_vmap_over_initial_states():
    """Mapping with vmap over a batch of initial states equals stepping each state alone (shape (3, 4) kept)."""
    q0, p0 = _chain_state()
    qs = jnp.stack([q0, 2.0 * q0, -q0])
    ps = jnp.stack([p0, -p0, 0.5 * p0])

    def f(q, p):
        return _step(Chain(), (q, p), 0.2, 0.1, CHAIN_PARAMS)[0]

    qb, pb = jax.vmap(f)(qs, ps)
    assert qb.shape == qs.shape
    assert pb.shape == ps.shape
    refs = [f(qs[i], ps[i]) for i in range(3)]
    ref = (jnp.stack([r[0] for r in refs]), jnp.stack([r[1] for r in refs]))
    defect = _max_abs_diff((qb, pb), ref)
    assert_roundoff(defect, scale=_max_abs(ref), n_ops=STEP_OPS, dtype="float64", label="verlet_vmap")


def test_check_grads_state_and_params():
    """Forward and reverse derivatives of one step w.r.t. state and params match finite differences."""

    def f(q, p, k, c):
        params = {"m": CHAIN_PARAMS["m"], "k": k, "c": c}
        (q1, p1), ss = _step(Chain(), (q, p), 0.2, 0.1, params)
        return q1, p1, ss.acceleration

    q0, p0 = _chain_state()
    check_grads(f, (q0, p0, jnp.asarray(0.9), jnp.asarray(0.6)), order=1, modes=["fwd", "rev"])


def test_traced_dt_and_no_retrace():
    """Time arguments may be traced (ScalarLike); repeated calls with new values do not retrace."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(s, t, dt):
        ss = VERLET.init(Forcing(), s, t, dt, {})
        return VERLET.step(Forcing(), s, ss, t, dt, {})[0]

    s0 = (jnp.asarray([0.4]), jnp.asarray([-0.2]))
    a = f(s0, jnp.asarray(0.2), jnp.asarray(0.1))
    b = f(s0, jnp.asarray(0.7), jnp.asarray(0.25))
    ref, _ = _step(Forcing(), s0, 0.7, 0.25, {})
    assert a[0].shape == b[0].shape
    assert_roundoff(_max_abs_diff(b, ref), scale=1.0, n_ops=STEP_OPS, dtype="float64", label="verlet_traced")


def test_integrate_equals_matrix_power():
    """``integrate`` with n = 12 steps on the harmonic oscillator gives M(h)^n z0 (h = 0.1, w = 1.3).

    Round-off: ``scale = max |M|^n max |z0|``, ``n_ops = n STEP_OPS``.
    """
    n, h, w = 12, 0.1, 1.3
    rec = SnapshotRecorder(observables=(), every=n)
    q0, p0 = jnp.asarray([1.0, -0.5]), jnp.asarray([0.0, 0.3])
    (qn, pn), _ = integrate(
        Harmonic(), VERLET, (q0, p0), t0=0.0, dt=h, n_snapshots=1, recorder=rec, params={"w": jnp.asarray(w)}
    )
    m = _verlet_matrix(h, w)
    expected = np.linalg.matrix_power(m, n) @ np.stack([np.asarray(q0), np.asarray(p0)])
    defect = max(
        float(np.max(np.abs(np.asarray(qn) - expected[0]))), float(np.max(np.abs(np.asarray(pn) - expected[1])))
    )
    scale = float(np.linalg.norm(m, np.inf)) ** n * _max_abs((q0, p0))
    assert_roundoff(defect, scale=scale, n_ops=n * STEP_OPS, dtype="float64", label="verlet_integrate_M^n")


def test_integrate_matches_step_loop():
    """``integrate`` (t advanced by dt per step, cache carried) equals a Python loop of steps.

    Time-dependent force, 3 x 4 steps. Round-off: ``scale = max |z_N|``, ``n_ops = N STEP_OPS``.
    """
    n_snap, every, dt = 3, 4, 0.05
    rec = SnapshotRecorder(observables=(), every=every)
    s0 = (jnp.asarray([0.4, 1.0]), jnp.asarray([-0.2, 0.3]))
    out, _ = jax.jit(
        lambda s: integrate(Forcing(), VERLET, s, t0=0.1, dt=dt, n_snapshots=n_snap, recorder=rec, params={})
    )(s0)
    s, t = s0, jnp.asarray(0.1)
    ss = VERLET.init(Forcing(), s, t, dt, {})
    for _ in range(n_snap * every):
        s, ss = VERLET.step(Forcing(), s, ss, t, dt, {})
        t = t + dt
    defect = _max_abs_diff(out, s)
    assert_roundoff(
        defect, scale=_max_abs(s), n_ops=n_snap * every * STEP_OPS, dtype="float64", label="verlet_integrate_loop"
    )


def test_integrate_float32_preserved():
    """Through ``integrate`` a float32 state stays float32 and finite."""
    params = {key: jnp.asarray(v, jnp.float32) for key, v in CHAIN_PARAMS.items()}
    rec = SnapshotRecorder(observables=(), every=5)
    s0 = _chain_state(jnp.float32)
    out, _ = integrate(Chain(), VERLET, s0, t0=0.0, dt=0.1, n_snapshots=2, recorder=rec, params=params)
    for leaf in jax.tree.leaves(out):
        assert leaf.dtype == jnp.float32
        assert np.all(np.isfinite(np.asarray(leaf)))
