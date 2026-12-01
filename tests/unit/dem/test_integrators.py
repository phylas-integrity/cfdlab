"""cfdlab.dem.integrators: the DEM predictor kick-drift-kick stepper for translation and rotation (contract 3.11).

Sections: constant-acceleration exactness (free fall, sliding with a capped friction force and torque), velocity
Verlet equivalence for a conservative normal contact, second order with a velocity-dependent (damped) contact,
history update inside the step, momentum and angular momentum of a frictional pair at round-off, TypeError for a
non-DEM model, shape, dtype, jit, vmap, AD and retracing.
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.dem.cases import sliding_sphere, sphere_state
from cfdlab.dem.contact import (
    ContactModel,
    LinearSpringDashpot,
    PlaneWall,
    contact_forces,
    damping_from_restitution,
    total_angular_momentum,
    total_momentum,
)
from cfdlab.dem.integrators import DEMKDK, DEMKDKState
from cfdlab.dem.models import LinearDEM
from cfdlab.testing.fixtures import LinearDecay
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

F64 = "float64"
C_PAIR = 240
FLOOR = PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))


def _model(k_n=100.0, e=1.0, mu=0.0, gamma_t=0.0, mu_r=0.0, k_t=40.0, walls=(FLOOR,), cap=1):
    cm = ContactModel(
        normal=LinearSpringDashpot(k_n=k_n, e=e), mu=mu, gamma_t=gamma_t, mu_r=mu_r, k_t_linear=k_t, walls=walls
    )
    return LinearDEM(contact=cm, cap=cap)


def _run(model, s, dt, n, params):
    stepper = DEMKDK()

    @eqx.filter_jit
    def go(s0):
        ss = stepper.init(model, s0, 0.0, dt, params)

        def body(carry, _):
            q, st, t = carry
            q, st = stepper.step(model, q, st, t, dt, params)
            return (q, st, t + dt), None

        (q, _, _), _ = jax.lax.scan(body, (s0, ss, jnp.asarray(0.0, s0.radius.dtype)), None, length=n)
        return q

    return go(s)


G = {"g": jnp.asarray([0.0, 0.0, -9.81])}


def test_order_attribute():
    """DEMKDK declares design order 2."""
    assert DEMKDK.order == 2


def test_free_fall_exact():
    """Constant acceleration: KDK reproduces x0 + v0 t + g t^2 / 2 and v0 + g t at round-off; spin is unchanged."""
    model = _model()
    s = sphere_state(
        [[0.0, 0.0, 100.0]], v=[[1.0, -0.5, 2.0]], omega=[[0.3, 0.0, -1.0]], radius=0.5, mass=2.0, n_walls=1
    )
    dt, n = 0.01, 200
    s1 = _run(model, s, dt, n, G)
    t = dt * n
    x = np.asarray([0.0 + 1.0 * t, -0.5 * t, 100.0 + 2.0 * t - 0.5 * 9.81 * t * t])
    assert_array_roundoff(s1.particles.positions[0], x, n_ops=6 * n, dtype=F64, label="free_fall_x")
    assert_array_roundoff(
        s1.particles.velocities[0], [1.0, -0.5, 2.0 - 9.81 * t], n_ops=4 * n, dtype=F64, label="free_fall_v"
    )
    assert (np.asarray(s1.omega[0]) == [0.3, 0.0, -1.0]).all()


def test_sliding_phase_exact():
    """Capped sliding friction is constant (mu m g): v_x = v0 - mu g t and omega_y = a mu m g t / I while slipping."""
    case = sliding_sphere(50)
    model, s0 = case.model, case.state0
    n = 100  # 4 percent of the run, well inside the sliding phase (t* = 0.0972, about 2300 / 3 steps)
    s1 = _run(model, s0, case.dt, n, case.params)
    t = case.dt * n
    m, R, mu, g = float(s0.mass[0]), float(s0.radius[0]), 0.3, 9.81
    a = R - (R - float(s0.particles.positions[0, 2])) / 2.0
    vx = 1.0 - mu * g * t
    wy = a * mu * m * g * t / (0.4 * m * R * R)
    assert_roundoff(float(s1.particles.velocities[0, 0]) - vx, scale=1.0, n_ops=8 * n, dtype=F64, label="slide_v")
    assert_roundoff(float(s1.omega[0, 1]) - wy, scale=abs(wy), n_ops=8 * n, dtype=F64, label="slide_omega")
    assert float(s1.particles.velocities[0, 0]) - a * float(s1.omega[0, 1]) > 0.5  # still slipping
    assert abs(wy) > 1.0  # the rotation kick is exercised (omega_y grows from 0)


def test_velocity_verlet_equivalence():
    """Conservative contact (e = 1, mu = 0): DEMKDK is velocity Verlet (Swope et al. 1982) on a bouncing sphere."""
    m, R, k, g, dt, n = 1.0, 0.5, 1e4, 9.81, 1e-3, 500
    model = _model(k_n=k)
    s = sphere_state([[0.0, 0.0, R + 0.05]], v=[[0.0, 0.0, -1.0]], radius=R, mass=m, n_walls=1)
    s1 = _run(model, s, dt, n, G)

    def acc(z):
        d = R - z
        return -g + (k * d / m if d > 0 else 0.0)

    z, v = R + 0.05, -1.0
    a = acc(z)
    bounced = False
    for _ in range(n):
        vh = v + 0.5 * dt * a
        z = z + dt * vh
        a = acc(z)
        v = vh + 0.5 * dt * a
        bounced |= v > 0
    assert bounced  # the reference left and re-entered contact
    assert_roundoff(float(s1.particles.positions[0, 2]) - z, scale=R, n_ops=20 * n, dtype=F64, label="vv_z")
    assert_roundoff(float(s1.particles.velocities[0, 2]) - v, scale=3.0, n_ops=20 * n, dtype=F64, label="vv_v")


@pytest.mark.slow  # 13.4 s loaded (9.5 s in another chunk); Phase 09 amendment 1 ruling
def test_second_order_damped_contact():
    """Predictor KDK is order 2 with a velocity-dependent force: damped linear contact under gravity, closed form."""
    m, R, k, g, e = 1.0, 1.0, 100.0, 1.0, 0.5
    eta = damping_from_restitution(e, k, m)
    model = _model(k_n=k, e=e)
    d_eq = m * g / k
    y0 = 0.5 * d_eq  # stays in contact: amplitude below the equilibrium overlap
    w0 = math.sqrt(k / m)
    zeta = eta / (2.0 * math.sqrt(k * m))
    wd = w0 * math.sqrt(1.0 - zeta**2)
    T = 1.0
    y_exact = y0 * math.exp(-zeta * w0 * T) * (math.cos(wd * T) + zeta * w0 / wd * math.sin(wd * T))
    z_exact = R - d_eq - y_exact
    hs, errs = [], []
    for n in (50, 100, 200, 400):
        s = sphere_state([[0.0, 0.0, R - d_eq - y0]], radius=R, mass=m, n_walls=1)
        s1 = _run(model, s, T / n, n, {"g": jnp.asarray([0.0, 0.0, -g])})
        hs.append(T / n)
        errs.append(abs(float(s1.particles.positions[0, 2]) - z_exact))
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=y0, label="demkdk_damped")


def _oblique_pair(dtype=jnp.float64):
    x = [[0.0, 0.0, 0.0], [0.24, 0.04, -0.02]]  # overlap 0.006 at t = 0
    v = [[0.6, 0.1, 0.0], [-0.4, -0.2, 0.3]]
    w = [[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]]
    return sphere_state(x, v=v, omega=w, radius=[0.15, 0.1], mass=[2.0, 0.7], dtype=dtype)


def _friction_model():
    return _model(k_n=1e3, e=0.5, mu=0.5, gamma_t=2.0, mu_r=0.1, k_t=200.0, walls=(), cap=2)


@pytest.mark.slow  # 13.5 s loaded (5.9 s in another chunk); Phase 09 amendment 1 ruling
def test_history_updated_inside_step():
    """The step evaluates contacts at (x_{n+1}, v*, omega*) with dt: its springs are the state's new history."""
    model, s = _friction_model(), _oblique_pair()
    dt = 1e-3
    stepper = DEMKDK()
    ss = stepper.init(model, s, 0.0, dt, {})
    assert isinstance(ss, DEMKDKState)
    s1, ss1 = stepper.step(model, s, ss, 0.0, dt, {})
    x1 = s.particles.positions + dt * (s.particles.velocities + 0.5 * dt * ss.a)
    v_star = s.particles.velocities + dt * ss.a
    w_star = s.omega + dt * ss.alpha
    moved = eqx.tree_at(lambda q: q.particles.positions, s, x1)
    ref = contact_forces(moved, v_star, w_star, model.contact, dt)
    assert_array_roundoff(s1.particles.positions, x1, n_ops=4, dtype=F64, label="kdk_x")
    assert_array_roundoff(s1.xi, ref.xi, n_ops=C_PAIR, dtype=F64, label="kdk_xi")
    assert_array_roundoff(s1.theta_r, ref.theta_r, n_ops=C_PAIR, dtype=F64, label="kdk_theta")
    assert_array_roundoff(ss1.a, ref.force / s.mass[:, None], n_ops=C_PAIR, dtype=F64, label="kdk_a")
    assert_array_roundoff(ss1.alpha, ref.torque / s.inertia[:, None], n_ops=C_PAIR, dtype=F64, label="kdk_alpha")
    w1 = s.omega + 0.5 * dt * ss.alpha + 0.5 * dt * ss1.alpha
    assert_array_roundoff(s1.omega, w1, n_ops=4, dtype=F64, label="kdk_omega")
    assert float(jnp.max(jnp.abs(s1.xi))) > 0.0
    assert float(jnp.max(jnp.abs(s1.theta_r))) > 0.0


def test_pair_momentum_and_angular_momentum():
    """Antisymmetric pair forces and lever-arm torques: P and L = sum m x x v + I omega conserved at round-off."""
    model, s = _friction_model(), _oblique_pair()
    n = 200
    s1 = _run(model, s, 2e-4, n, {})
    m, inertia = np.asarray(s.mass), np.asarray(s.inertia)

    def scales(q):
        x, v, w = (np.asarray(a) for a in (q.particles.positions, q.particles.velocities, q.omega))
        sp = np.sum(m * np.linalg.norm(v, axis=1))
        sl = np.sum(m * np.linalg.norm(x, axis=1) * np.linalg.norm(v, axis=1) + inertia * np.linalg.norm(w, axis=1))
        return sp, sl

    sp, sl = (max(a, b) for a, b in zip(scales(s), scales(s1), strict=True))
    n_ops = n * model.ops_per_step()
    dp = float(jnp.max(jnp.abs(total_momentum(s1) - total_momentum(s))))
    dl = float(jnp.max(jnp.abs(total_angular_momentum(s1) - total_angular_momentum(s))))
    assert_roundoff(dp, scale=sp, n_ops=n_ops, dtype=F64, label="pair_momentum")
    assert_roundoff(dl, scale=sl, n_ops=n_ops, dtype=F64, label="pair_angular_momentum")
    dke = float(
        jnp.sum(s1.mass[:, None] * s1.particles.velocities**2) - jnp.sum(s.mass[:, None] * s.particles.velocities**2)
    )
    assert abs(dke) > 1e-3  # the contact acted (non-vacuous)


def test_non_dem_model_raises_type_error():
    """DEMKDK needs an AbstractDEMModel (the history update needs dt): any other model raises TypeError."""
    stepper = DEMKDK()
    model: Any = LinearDecay()  # deliberately not a DEM model
    u = _oblique_pair()  # a DEM state, so only the model type is wrong
    with pytest.raises(TypeError, match="AbstractDEMModel"):
        stepper.init(model, u, 0.0, 0.1, {"k": 1.0})
    with pytest.raises(TypeError, match="AbstractDEMModel"):
        stepper.step(model, u, DEMKDKState(a=jnp.zeros((2, 3)), alpha=jnp.zeros((2, 3))), 0.0, 0.1, {"k": 1.0})


def test_int_config_accepted():
    """Integer t0, t and dt (ScalarLike) are accepted; DEMKDK has no static configuration and no ValueError rule."""
    model, s = _friction_model(), _oblique_pair()
    stepper = DEMKDK()
    ss = stepper.init(model, s, 0, 1, {})
    s1, _ = stepper.step(model, s, ss, 0, 1, {})
    assert s1.particles.positions.dtype == jnp.float64


@pytest.mark.slow  # float32 41.7 s, float64 20.9 s loaded; Phase 09 amendment 1 ruling
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_shape_dtype_jit_vmap(dtype):
    """Step keeps shapes and dtype (float32 stays float32); jit and vmap agree with eager evaluation."""
    model, s = _friction_model(), _oblique_pair(dtype)
    stepper = DEMKDK()
    dt = jnp.asarray(1e-3, dtype)
    ss = stepper.init(model, s, 0.0, dt, {})
    assert ss.a.shape == (2, 3)
    assert ss.a.dtype == dtype
    assert ss.alpha.dtype == dtype
    eager = stepper.step(model, s, ss, 0.0, dt, {})
    jitted = eqx.filter_jit(stepper.step)(model, s, ss, 0.0, dt, {})
    name = str(jnp.dtype(dtype))
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted), strict=True):
        assert a.shape == b.shape
        assert a.dtype == b.dtype
        if a.size and jnp.issubdtype(a.dtype, jnp.floating):
            assert a.dtype == dtype
            assert_array_roundoff(b, a, n_ops=4 * C_PAIR, dtype=name, label="step_jit")
    batch = jax.tree.map(lambda a: jnp.stack([a, a]), (s, ss))
    vm = eqx.filter_vmap(lambda q, st: stepper.step(model, q, st, 0.0, dt, {}))(*batch)
    assert vm[0].particles.positions.shape == (2, 2, 3)
    assert_array_roundoff(vm[0].omega[1], eager[0].omega, n_ops=4 * C_PAIR, dtype=name, label="step_vmap")


@pytest.mark.slow  # 37.7 s loaded; Phase 09 amendment 1 ruling
def test_step_check_grads():
    """In one contact regime (normal contact only) a step is smooth in the initial positions: check_grads fwd, rev."""
    model = _model(k_n=100.0, e=0.5)
    s = sphere_state([[0.0, 0.0, 0.98]], v=[[0.1, 0.0, -0.2]], radius=1.0, mass=1.0, n_walls=1)
    stepper = DEMKDK()

    def f(x):
        q = eqx.tree_at(lambda c: c.particles.positions, s, jnp.asarray(x))  # check_grads passes NumPy arrays
        ss = stepper.init(model, q, 0.0, 1e-2, G)
        q1, ss1 = stepper.step(model, q, ss, 0.0, 1e-2, G)
        return q1.particles.positions, q1.particles.velocities, ss1.a

    check_grads(f, (s.particles.positions,), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted steps with equal shapes trace once (eqx.debug.assert_max_traces)."""
    model, s = _friction_model(), _oblique_pair()
    stepper = DEMKDK()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def step(q, st, t):
        return stepper.step(model, q, st, t, 1e-3, {})

    ss = stepper.init(model, s, 0.0, 1e-3, {})
    s1, ss1 = step(s, ss, jnp.asarray(0.0))
    step(s1, ss1, jnp.asarray(1e-3))
