"""cfdlab.dem.contact: DEM normal laws, tangential and rolling springs with caps, walls, totals (contract 3.10).

Sections: law values (linear spring-dashpot, Hertz-Mindlin with Tsuji damping), the restitution inverse, pair
geometry and lever arms, tangential and rolling springs with their Coulomb caps, antisymmetric history, walls,
momentum and angular-momentum balance of one evaluation, potential energy, totals, ValueError rules, shape, dtype,
jit, vmap, AD and retracing.
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.dem.contact import (
    AbstractNormalLaw,
    ContactModel,
    ContactResult,
    DEMSpheres,
    HertzMindlin,
    LinearSpringDashpot,
    PlaneWall,
    check_spheres,
    contact_forces,
    damping_from_restitution,
    potential_energy,
    total_angular_momentum,
    total_momentum,
)
from cfdlab.particles.container import ParticleContainer
from cfdlab.testing.tolerances import (
    ToleranceError,
    assert_array_roundoff,
    assert_roundoff,
    observed_order,
)

pytestmark = pytest.mark.unit

RNG = np.random.default_rng(20261124)
C_PAIR = 240  # flops per ordered pair, stated in the module docstring of cfdlab.dem.contact
F64 = "float64"


def _spheres(x, v=None, omega=None, radius=None, mass=None, n_walls=0, active=None, dtype=jnp.float64):
    """DEMSpheres with zero contact history; I = 2/5 m R^2 and volumes pi d^3 / 6."""
    x = np.asarray(x, float)
    cap = x.shape[0]
    v = np.zeros((cap, 3)) if v is None else np.asarray(v, float)
    omega = np.zeros((cap, 3)) if omega is None else np.asarray(omega, float)
    radius = np.ones(cap) if radius is None else np.asarray(radius, float)
    mass = np.ones(cap) if mass is None else np.asarray(mass, float)
    active = np.ones(cap, bool) if active is None else np.asarray(active, bool)
    a = lambda y: jnp.asarray(y, dtype=dtype)  # noqa: E731
    pc = ParticleContainer(
        positions=a(x),
        velocities=a(v),
        volumes=a(np.pi * (2 * radius) ** 3 / 6),
        active=jnp.asarray(active),
        overflow=jnp.asarray(False),
        ndim=3,
    )
    return DEMSpheres(
        particles=pc,
        omega=a(omega),
        radius=a(radius),
        mass=a(mass),
        inertia=a(0.4 * mass * radius**2),
        xi=jnp.zeros((cap, cap, 3), dtype),
        xi_wall=jnp.zeros((cap, n_walls, 3), dtype),
        theta_r=jnp.zeros((cap, cap, 3), dtype),
        theta_r_wall=jnp.zeros((cap, n_walls, 3), dtype),
    )


def _cm(normal, mu=1.0, gamma_t=0.5, mu_r=0.0, k_t=40.0, walls=()):
    return ContactModel(normal=normal, mu=mu, gamma_t=gamma_t, mu_r=mu_r, k_t_linear=k_t, walls=walls)


_contact_jit = eqx.filter_jit(contact_forces)  # jitted for speed; eager agreement is test_shape_dtype_jit_vmap


def _run(s, cm, dt=0.01):
    return _contact_jit(s, s.particles.velocities, s.omega, cm, jnp.asarray(dt, s.radius.dtype))


def _cluster(n=6, seed=0, n_walls=0):
    """Build n unequal spheres in a box of side 1.2 (many overlaps), random velocities and spins."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.2, (n, 3))
    return _spheres(
        x,
        v=rng.normal(size=(n, 3)),
        omega=rng.normal(size=(n, 3)),
        radius=rng.uniform(0.3, 0.5, n),
        mass=rng.uniform(0.5, 2.0, n),
        n_walls=n_walls,
    )


# --------------------------------------------------------------------------------------------
# normal laws and restitution
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("e", [0.1, 0.5, 0.9, 1.0])
def test_damping_from_restitution_inverse(e):
    """Damped-oscillator restitution e = exp(-pi zeta / sqrt(1 - zeta^2)), zeta = eta / (2 sqrt(m k)), inverts eta."""
    k, m = 3.0, 0.7
    eta = damping_from_restitution(e, k, m)
    assert isinstance(eta, float)
    zeta = eta / (2.0 * math.sqrt(m * k))
    e_back = math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta**2))
    assert_roundoff(e_back - e, scale=1.0, n_ops=20, dtype=F64, label=f"restitution_inverse_{e}")
    expect = -2.0 * math.log(e) * math.sqrt(m * k) / math.sqrt(math.pi**2 + math.log(e) ** 2)
    assert_roundoff(eta - expect, scale=max(eta, 1.0), n_ops=10, dtype=F64, label=f"eta_n_{e}")


def test_linear_law_values():
    """Linear spring-dashpot: F = k_n delta + eta_n delta_dot (signed), U = k_n delta^2 / 2, eta_n from e and m*."""
    law = LinearSpringDashpot(k_n=100.0, e=0.5)
    eta = damping_from_restitution(0.5, 100.0, 0.25)
    delta = jnp.asarray([0.01, 0.02, 0.005])
    dd = jnp.asarray([0.3, -0.4, -2.0])
    f = law.force(delta, dd, jnp.full(3, 0.5), jnp.full(3, 0.25))
    expect = 100.0 * np.asarray(delta) + eta * np.asarray(dd)
    assert_array_roundoff(f, expect, n_ops=8, dtype=F64, label="linear_force")
    assert float(f[2]) < 0.0  # the dashpot pulls while unloading fast: the force is not clipped (decision 5)
    u = law.potential(delta, jnp.full(3, 0.5))
    assert_array_roundoff(u, 50.0 * np.asarray(delta) ** 2, n_ops=4, dtype=F64, label="linear_potential")
    kt = law.tangential_stiffness(delta, jnp.full(3, 0.5))
    assert_array_roundoff(kt, np.full(3, 100.0), n_ops=1, dtype=F64, label="linear_kt")


def test_hertz_law_values():
    """Hertz-Mindlin: (4/3) E* sqrt(R* d) d + alpha_T sqrt(m* k_H) d^(1/4) d_dot, U = (8/15) E* sqrt(R*) d^(5/2)."""
    E, nu, alpha = 1.0, 0.25, 0.3
    law = HertzMindlin(E=E, nu_p=nu, alpha_T=alpha)
    es = E / (2.0 * (1.0 - nu**2))
    gs = E / (4.0 * (2.0 - nu) * (1.0 + nu))
    d = np.asarray([0.04, 0.01, 0.2])
    dd = np.asarray([0.5, -0.1, 0.0])
    r, m = np.asarray([0.5, 1.0, 0.25]), np.asarray([0.5, 2.0, 1.0])
    kh = 4.0 / 3.0 * es * np.sqrt(r)
    expect = kh * d**1.5 + alpha * np.sqrt(m * kh) * d**0.25 * dd
    j = jnp.asarray
    assert_array_roundoff(law.force(j(d), j(dd), j(r), j(m)), expect, n_ops=16, dtype=F64, label="hertz_force")
    u = law.potential(j(d), j(r))
    assert_array_roundoff(u, 8.0 / 15.0 * es * np.sqrt(r) * d**2.5, n_ops=12, dtype=F64, label="hertz_potential")
    kt = law.tangential_stiffness(j(d), j(r))
    assert_array_roundoff(kt, 8.0 * gs * np.sqrt(r * d), n_ops=8, dtype=F64, label="hertz_kt")
    # the elastic force is the derivative of the potential
    du = jax.vmap(jax.grad(law.potential))(j(d), j(r))
    assert_array_roundoff(du, kh * d**1.5, n_ops=16, dtype=F64, label="hertz_dU")
    # outside contact the Hertz law is zero and finite, its gradient too
    z = law.force(j([-0.1, 0.0]), j([1.0, 1.0]), j([1.0, 1.0]), j([1.0, 1.0]))
    np.testing.assert_array_equal(np.asarray(z), np.zeros(2))
    g = jax.grad(lambda x: law.force(x, j(1.0), j(1.0), j(1.0)))(j(-0.1))
    assert float(g) == 0.0


def test_hertz_force_exponent():
    """Hertz (1882): the elastic force scales as delta^(3/2); the linear law gives slope 1 (negative control)."""
    deltas = [1e-3, 1e-2, 1e-1]
    hz = HertzMindlin(E=1.0, nu_p=0.3, alpha_T=0.0)
    lin = LinearSpringDashpot(k_n=1.0, e=1.0)
    one = jnp.asarray(1.0)
    fh = [float(hz.force(jnp.asarray(d), jnp.asarray(0.0), one, one)) for d in deltas]
    fl = [float(lin.force(jnp.asarray(d), jnp.asarray(0.0), one, one)) for d in deltas]
    p_h, _ = observed_order(deltas, fh)
    assert_roundoff(p_h - 1.5, scale=1.5, n_ops=64, dtype=F64, label="hertz_exponent")
    p_l, _ = observed_order(deltas, fl)
    assert_roundoff(p_l - 1.0, scale=1.0, n_ops=64, dtype=F64, label="linear_exponent")
    with pytest.raises(ToleranceError):
        assert_roundoff(p_l - 1.5, scale=1.5, n_ops=64, dtype=F64, label="linear_exponent_negative")


# --------------------------------------------------------------------------------------------
# pair geometry, tangential spring, Coulomb cap
# --------------------------------------------------------------------------------------------


def _pair(r1=1.0, mu=1.0, dt=0.01):
    """Spheres R0 = 1 at the origin and R1 on the x axis with overlap 0.1; sphere 0 slides at 0.2 in +y."""
    s = _spheres([[0.0, 0, 0], [1.0 + r1 - 0.1, 0, 0]], v=[[0.0, 0.2, 0], [0, 0, 0]], radius=[1.0, r1])
    cm = _cm(LinearSpringDashpot(k_n=100.0, e=1.0), mu=mu)
    return s, cm, _run(s, cm, dt)


@pytest.mark.parametrize("r1", [1.0, 0.5])
def test_pair_hand_values_and_lever_arms(r1):
    """Cundall-Strack spring from zero history: xi = v_t dt, F_t = -k_t xi - gamma_t v_t; arms a_i = R_i - delta/2."""
    _, _, res = _pair(r1)
    assert isinstance(res, ContactResult)
    f_n, f_t = 10.0, -40.0 * 0.002 - 0.5 * 0.2  # k_n delta; trial tangential force (below the cap mu F_n = 10)
    a0, a1 = 1.0 - 0.05, r1 - 0.05
    assert_roundoff(a0 + a1 - (1.0 + r1 - 0.1), scale=2.0, n_ops=4, dtype=F64, label="arms_sum_distance")
    expect_f = np.array([[-f_n, f_t, 0.0], [f_n, -f_t, 0.0]])
    assert_array_roundoff(res.force, expect_f, n_ops=C_PAIR, dtype=F64, label="pair_force")
    expect_tq = np.array([[0.0, 0.0, a0 * f_t], [0.0, 0.0, a1 * f_t]])  # a_i n x F_t on i, a_j n x F_t on j
    assert_array_roundoff(res.torque, expect_tq, n_ops=C_PAIR, dtype=F64, label="pair_torque")
    assert_array_roundoff(res.normal_force, np.array([[0, f_n], [f_n, 0]]), n_ops=8, dtype=F64, label="pair_fn")
    assert_array_roundoff(res.xi[0, 1], np.array([0, 0.002, 0]), n_ops=8, dtype=F64, label="pair_xi")
    assert_array_roundoff(res.xi[1, 0], np.array([0, -0.002, 0]), n_ops=8, dtype=F64, label="pair_xi_ji")
    assert_array_roundoff(res.tangential_force[0, 1], np.array([0, f_t, 0]), n_ops=16, dtype=F64, label="pair_ft")
    assert not bool(jnp.any(res.sliding))
    np.testing.assert_array_equal(np.asarray(res.theta_r), np.zeros((2, 2, 3)))


def test_coulomb_cap_sliding():
    """Coulomb cap (Luding 2008): |F_t| = mu F_n when the trial force exceeds it, xi = -(F_t + gamma_t v_t)/k_t."""
    s, cm, res = _pair(1.0, mu=0.0125)  # cap 0.125 below the trial 0.18
    assert bool(res.sliding[0, 1])
    assert bool(res.sliding[1, 0])
    assert_array_roundoff(res.tangential_force[0, 1], np.array([0, -0.125, 0]), n_ops=16, dtype=F64, label="cap_ft")
    xi = -(-0.125 + 0.5 * 0.2) / 40.0
    assert_array_roundoff(res.xi[0, 1], np.array([0, xi, 0]), n_ops=16, dtype=F64, label="cap_xi")
    # next step with the capped history: still sliding, the force stays on the cone
    s2 = eqx.tree_at(lambda t: t.xi, s, res.xi)
    res2 = _run(s2, cm)
    assert bool(res2.sliding[0, 1])
    mag = float(jnp.linalg.norm(res2.tangential_force[0, 1]))
    assert_roundoff(mag - 0.125, scale=0.125, n_ops=16, dtype=F64, label="cap_cone")


def test_cap_zero_when_dashpot_pulls():
    """Only the cap uses max(F_n, 0): a pulling dashpot (F_n < 0) leaves no friction, and the normal force is signed."""
    s = _spheres([[0.0, 0, 0], [1.99, 0, 0]], v=[[-2.0, 0.2, 0], [0, 0, 0]])
    cm = _cm(LinearSpringDashpot(k_n=100.0, e=0.1))
    res = _run(s, cm)
    eta = damping_from_restitution(0.1, 100.0, 0.5)
    fn = 100.0 * 0.01 - eta * 2.0
    assert fn < 0.0
    assert_roundoff(float(res.normal_force[0, 1]) - fn, scale=abs(fn), n_ops=16, dtype=F64, label="pull_fn")
    np.testing.assert_array_equal(np.asarray(res.tangential_force[0, 1]), np.zeros(3))
    assert bool(res.sliding[0, 1])


def test_no_contact_resets_history():
    """Outside contact (delta <= 0) every force is zero and the springs are reset to zero."""
    s = _spheres([[0.0, 0, 0], [2.5, 0, 0]], v=[[0.0, 0.2, 0], [0, 0, 0]], omega=[[0, 0, 1.0], [0, 1.0, 0]])
    s = eqx.tree_at(lambda t: (t.xi, t.theta_r), s, (jnp.ones((2, 2, 3)), jnp.ones((2, 2, 3))))
    res = _run(s, _cm(LinearSpringDashpot(k_n=100.0, e=0.5), mu_r=0.1))
    for leaf in (res.force, res.torque, res.xi, res.theta_r, res.normal_force, res.tangential_force):
        np.testing.assert_array_equal(np.asarray(leaf), np.zeros(leaf.shape))


def test_inactive_slots_ignored():
    """Inactive slots are masked out: an overlapping inactive sphere exerts and receives nothing."""
    x = [[0.0, 0, 0], [1.9, 0, 0], [0.5, 0, 0]]
    s = _spheres(x, v=[[0.0, 0.2, 0], [0, 0, 0], [0, 0, 0]], active=[True, True, False], mass=[1.0, 1.0, 0.0])
    s_ref = _spheres(x[:2], v=[[0.0, 0.2, 0], [0, 0, 0]])
    cm = _cm(LinearSpringDashpot(k_n=100.0, e=0.5))
    res, ref = _run(s, cm), _run(s_ref, cm)
    assert_array_roundoff(res.force[:2], ref.force, n_ops=C_PAIR, dtype=F64, label="inactive_force")
    np.testing.assert_array_equal(np.asarray(res.force[2]), np.zeros(3))
    np.testing.assert_array_equal(np.asarray(res.normal_force[:, 2]), np.zeros(3))
    assert bool(jnp.all(jnp.isfinite(res.force)))


# --------------------------------------------------------------------------------------------
# rolling resistance, antisymmetric history, walls
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("mu_r", "capped"), [(10.0, False), (1e-3, True)])
def test_rolling_spring_and_cap(mu_r, capped):
    """Ai et al. (2011) type C without damper: theta_r += omega_r dt, M_r = -k_t R*^2 theta_r capped at mu_r R* F_n."""
    w = 3.0  # counter-rotation without slip: a (omega_i + omega_j) = 0, omega_r = 2 w e_z
    s = _spheres([[0.0, 0, 0], [1.9, 0, 0]], omega=[[0, 0, w], [0, 0, -w]])
    cm = _cm(LinearSpringDashpot(k_n=100.0, e=1.0), mu_r=mu_r)
    res = _run(s, cm)
    # no slip: a (omega_i + omega_j) vanishes up to the rounding of a w (a fused multiply-add may keep it)
    scale = (0.5 + 40.0 * 0.01) * 0.95 * w  # (gamma_t + k_t dt) times the cancelling a w terms
    ft_max = float(jnp.max(jnp.abs(res.tangential_force)))
    assert_roundoff(ft_max, scale=scale, n_ops=32, dtype=F64, label="roll_no_ft")
    k_r = 40.0 * 0.5**2
    m_free = -k_r * 2 * w * 0.01
    m_cap = mu_r * 0.5 * 10.0
    m_r = -m_cap if capped else m_free
    assert (abs(m_free) > m_cap) == capped
    expect_tq = np.array([[0, 0, m_r], [0, 0, -m_r]])
    defect = float(np.max(np.abs(np.asarray(res.torque) - expect_tq)))
    # scale: M_r plus the arm a = 0.95 times the cancelled tangential terms
    assert_roundoff(defect, scale=abs(m_r) + 0.95 * scale, n_ops=32, dtype=F64, label="roll_tq")
    theta = -m_r / k_r
    assert_array_roundoff(res.theta_r[0, 1], np.array([0, 0, theta]), n_ops=32, dtype=F64, label="roll_theta")
    assert_array_roundoff(res.theta_r[1, 0], np.array([0, 0, -theta]), n_ops=32, dtype=F64, label="roll_theta_ji")


def test_history_antisymmetric():
    """Pair terms are antisymmetric in (i, j): xi_ji = -xi_ij, theta_ji = -theta_ij, F_t,ji = -F_t,ij exactly."""
    s = _cluster(6, seed=1)
    cm = _cm(LinearSpringDashpot(k_n=100.0, e=0.5), mu=0.3, mu_r=0.05)
    n_contact = 0
    for _ in range(5):
        res = _run(s, cm, dt=0.02)
        x = s.particles.positions + 0.02 * s.particles.velocities
        s = eqx.tree_at(lambda t: (t.particles.positions, t.xi, t.theta_r), s, (x, res.xi, res.theta_r))
        for leaf in (res.xi, res.theta_r, res.tangential_force):
            np.testing.assert_array_equal(np.asarray(leaf), -np.asarray(leaf).transpose(1, 0, 2))
        np.testing.assert_array_equal(np.asarray(res.normal_force), np.asarray(res.normal_force).T)
        np.testing.assert_array_equal(np.asarray(res.sliding), np.asarray(res.sliding).T)
        n_contact += int(jnp.sum(res.normal_force != 0))
    assert n_contact > 0
    assert float(jnp.max(jnp.abs(s.xi))) > 0.0


def test_wall_contact():
    """Plane wall: R* = R, m* = m, overlap R - (x - p) . n_w, force F_n n_w, arm R - delta/2, sliding friction."""
    wall = PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    s = _spheres([[0.0, 0.0, 0.45]], v=[[0.3, 0.0, -0.2]], radius=[0.5], mass=[2.0], n_walls=1)
    law = LinearSpringDashpot(k_n=100.0, e=0.5)
    res = _run(s, _cm(law, mu=0.5, walls=(wall,)))
    fn = 100.0 * 0.05 + damping_from_restitution(0.5, 100.0, 2.0) * 0.2
    ft = -40.0 * 0.003 - 0.5 * 0.3  # trial, below mu F_n
    a = 0.5 - 0.025
    assert_roundoff(float(res.wall_normal_force[0, 0]) - fn, scale=fn, n_ops=16, dtype=F64, label="wall_fn")
    assert_array_roundoff(res.force[0], np.array([ft, 0.0, fn]), n_ops=C_PAIR, dtype=F64, label="wall_force")
    assert_array_roundoff(res.torque[0], np.array([0.0, -a * ft, 0.0]), n_ops=C_PAIR, dtype=F64, label="wall_tq")
    assert_array_roundoff(res.xi_wall[0, 0], np.array([0.003, 0, 0]), n_ops=8, dtype=F64, label="wall_xi")
    assert_array_roundoff(res.wall_tangential_force[0, 0], np.array([ft, 0, 0]), n_ops=8, dtype=F64, label="wall_ft")
    # sliding at mu = 0.01
    res = _run(s, _cm(law, mu=0.01, walls=(wall,)))
    assert_array_roundoff(res.force[0], np.array([-0.01 * fn, 0, fn]), n_ops=C_PAIR, dtype=F64, label="wall_slide")
    # a sphere away from the wall feels nothing and its history is reset
    s_far = eqx.tree_at(
        lambda t: (t.particles.positions, t.xi_wall), s, (jnp.asarray([[0, 0, 0.6]]), jnp.ones((1, 1, 3)))
    )
    res = _run(s_far, _cm(law, mu=0.5, walls=(wall,)))
    np.testing.assert_array_equal(np.asarray(res.force), np.zeros((1, 3)))
    np.testing.assert_array_equal(np.asarray(res.xi_wall), np.zeros((1, 1, 3)))


def test_wall_rolling_torque():
    """A spinning sphere at rest on a wall: v_c = a omega x n gives friction, rolling torque -k_t R^2 omega dt."""
    wall = PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    s = _spheres([[0.0, 0.0, 0.45]], omega=[[0.0, 2.0, 0.0]], radius=[0.5], n_walls=1)
    res = _run(s, _cm(LinearSpringDashpot(k_n=100.0, e=1.0), mu=10.0, mu_r=10.0, walls=(wall,)))
    a = 0.475
    vt = a * 2.0  # omega_y e_y x (-e_z) = -e_x, times a: v_c = -0.95 e_x
    ft = 40.0 * vt * 0.01 + 0.5 * vt  # opposes v_c
    m_r = -40.0 * 0.25 * 2.0 * 0.01
    expect_tq = np.array([0.0, -a * ft + m_r, 0.0])
    assert_array_roundoff(res.force[0], np.array([ft, 0, 5.0]), n_ops=C_PAIR, dtype=F64, label="wall_spin_force")
    assert_array_roundoff(res.torque[0], expect_tq, n_ops=C_PAIR, dtype=F64, label="wall_spin_torque")


# --------------------------------------------------------------------------------------------
# balance of one evaluation, potential energy, totals
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("law", ["linear", "hertz"])
def test_pair_forces_balance(law):
    """Newton's third law and the lever-arm identity: sum F = 0 and sum (x x F + T) = 0 at round-off (no walls)."""
    normal = LinearSpringDashpot(k_n=100.0, e=0.5) if law == "linear" else HertzMindlin(E=200.0, nu_p=0.3, alpha_T=0.3)
    cm = ContactModel(
        normal=normal, mu=0.3, gamma_t=0.5, mu_r=0.05, k_t_linear=40.0 if law == "linear" else None, walls=()
    )
    s = _cluster(8, seed=2)
    first = _run(s, cm, 0.05)
    s = eqx.tree_at(lambda t: (t.xi, t.theta_r), s, (first.xi, first.theta_r))
    res = _run(s, cm, 0.05)
    x = np.asarray(s.particles.positions)
    fn = np.abs(np.asarray(res.normal_force))
    ft = np.linalg.norm(np.asarray(res.tangential_force), axis=-1)
    assert int(np.sum(fn > 0)) >= 4
    assert bool(jnp.any(res.sliding))
    n_ops = C_PAIR * 8 * 8
    scale_f = float(np.sum(fn + ft))
    for k in range(3):
        assert_roundoff(float(jnp.sum(res.force[:, k])), scale=scale_f, n_ops=n_ops, dtype=F64, label=f"{law}_P{k}")
    lever = np.linalg.norm(x, axis=-1)[:, None] * (fn + ft)
    scale_l = float(np.sum(lever) + np.sum(np.linalg.norm(np.asarray(res.torque), axis=-1)))
    ang = np.cross(x, np.asarray(res.force)).sum(0) + np.asarray(res.torque).sum(0)
    for k in range(3):
        assert_roundoff(float(ang[k]), scale=scale_l, n_ops=n_ops, dtype=F64, label=f"{law}_L{k}")


@pytest.mark.parametrize(
    "law", [pytest.param("linear", marks=pytest.mark.slow), "hertz"]
)  # linear measured 12.7 s (slow)
def test_potential_energy_gradient(law):
    """Conservative normal force: with no motion and no friction, F_i = -dU/dx_i (pairs and walls)."""
    normal = LinearSpringDashpot(k_n=100.0, e=0.5) if law == "linear" else HertzMindlin(E=200.0, nu_p=0.3, alpha_T=0.3)
    walls = (PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0)), PlaneWall(point=(1.2, 0, 0), normal=(-1, 0, 0)))
    cm = ContactModel(normal=normal, mu=0.0, gamma_t=0.0, mu_r=0.0, k_t_linear=40.0, walls=walls)
    s = _cluster(6, seed=3, n_walls=2)
    s = eqx.tree_at(lambda t: (t.particles.velocities, t.omega), s, (jnp.zeros((6, 3)), jnp.zeros((6, 3))))
    res = _run(s, cm)
    assert float(jnp.max(jnp.abs(res.wall_normal_force))) > 0.0

    def u(x):
        return potential_energy(eqx.tree_at(lambda t: t.particles.positions, s, x), cm)

    g = jax.jit(jax.grad(u))(s.particles.positions)
    assert_array_roundoff(-g, res.force, n_ops=C_PAIR * 8, dtype=F64, label=f"{law}_dU")
    assert float(u(s.particles.positions)) > 0.0


def test_potential_energy_hand():
    """Two linear contacts and one wall contact: U = sum k_n delta^2 / 2 over contacts (pairs counted once)."""
    wall = PlaneWall(point=(0.0, 0.0, -1.0), normal=(0.0, 0.0, 1.0))
    s = _spheres([[0.0, 0, -0.1], [1.9, 0, 0], [3.7, 0, 0]], n_walls=1)
    cm = _cm(LinearSpringDashpot(k_n=100.0, e=0.5), walls=(wall,))
    d01 = 2.0 - math.hypot(1.9, 0.1)  # pair (0, 1); pair (1, 2) overlaps 0.2, the wall contact 0.1, pair (0, 2) none
    expect = 50.0 * (d01**2 + 0.2**2 + 0.1**2)
    assert_roundoff(float(potential_energy(s, cm)) - expect, scale=expect, n_ops=64, dtype=F64, label="U_hand")


def test_totals_hand():
    """P = sum m v and L = sum (m x x v + I omega) over active slots, I = 2/5 m R^2."""
    s = _spheres(
        [[1.0, 0, 0], [0, 2.0, 0], [5, 5, 5]],
        v=[[0, 1.0, 0], [3.0, 0, 0], [9, 9, 9]],
        omega=[[0, 0, 1.0], [0, 0, 0], [9, 9, 9]],
        mass=[2.0, 1.0, 7.0],
        active=[True, True, False],
    )
    assert_array_roundoff(total_momentum(s), np.array([3.0, 2.0, 0.0]), n_ops=4, dtype=F64, label="P_hand")
    lz = 2.0 * 1.0 + 1.0 * (-2.0 * 3.0) + 0.4 * 2.0 * 1.0
    assert_array_roundoff(total_angular_momentum(s), np.array([0, 0, lz]), n_ops=8, dtype=F64, label="L_hand")


# --------------------------------------------------------------------------------------------
# ValueError rules, int config
# --------------------------------------------------------------------------------------------

_LIN = LinearSpringDashpot(k_n=1.0, e=0.5)


def _bad_spheres_ndim():
    pc = ParticleContainer(
        positions=jnp.zeros((2, 2)),
        velocities=jnp.zeros((2, 2)),
        volumes=jnp.ones(2),
        active=jnp.ones(2, bool),
        overflow=jnp.asarray(False),
        ndim=2,
    )
    z = jnp.zeros(2)
    DEMSpheres(
        pc,
        jnp.zeros((2, 3)),
        z + 1,
        z + 1,
        z + 1,
        jnp.zeros((2, 2, 3)),
        jnp.zeros((2, 0, 3)),
        jnp.zeros((2, 2, 3)),
        jnp.zeros((2, 0, 3)),
    )


INVALID = {
    "hertz_E": (lambda: HertzMindlin(E=0.0, nu_p=0.3, alpha_T=0.1), "E"),
    "hertz_nu_low": (lambda: HertzMindlin(E=1.0, nu_p=-1.0, alpha_T=0.1), "nu_p"),
    "hertz_nu_high": (lambda: HertzMindlin(E=1.0, nu_p=0.5, alpha_T=0.1), "nu_p"),
    "hertz_alpha_T": (lambda: HertzMindlin(E=1.0, nu_p=0.3, alpha_T=-0.1), "alpha_T"),
    "linear_k_n": (lambda: LinearSpringDashpot(k_n=0.0, e=0.5), "k_n"),
    "linear_e_zero": (lambda: LinearSpringDashpot(k_n=1.0, e=0.0), "e"),
    "linear_e_above_one": (lambda: LinearSpringDashpot(k_n=1.0, e=1.5), "e"),
    "mu": (lambda: ContactModel(_LIN, -0.1, 0.0, 0.0, 1.0, ()), "mu"),
    "mu_r": (lambda: ContactModel(_LIN, 0.1, 0.0, -0.1, 1.0, ()), "mu_r"),
    "gamma_t": (lambda: ContactModel(_LIN, 0.1, -1.0, 0.0, 1.0, ()), "gamma_t"),
    "k_t": (lambda: ContactModel(_LIN, 0.1, 0.0, 0.0, 0.0, ()), "k_t_linear"),
    "k_t_missing_linear": (lambda: ContactModel(_LIN, 0.1, 0.0, 0.0, None, ()), "k_t_linear"),
    "wall_normal": (lambda: PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0 + 1e-9)), "normal"),
    "wall_dim": (lambda: PlaneWall(point=(0.0, 0.0), normal=(0.0, 1.0)), "3"),
    "spheres_ndim": (_bad_spheres_ndim, "ndim"),
    "spheres_radius": (lambda: check_spheres(_spheres([[0.0, 0, 0], [3, 0, 0]], radius=[1.0, 0.0])), "radius"),
    "spheres_density": (lambda: check_spheres(_spheres([[0.0, 0, 0], [3, 0, 0]], mass=[1.0, -1.0])), "density"),
    "restitution_e": (lambda: damping_from_restitution(0.0, 1.0, 1.0), "e"),
    "restitution_k_n": (lambda: damping_from_restitution(0.5, 0.0, 1.0), "k_n"),
    "restitution_m_eff": (lambda: damping_from_restitution(0.5, 1.0, 0.0), "m_eff"),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Each ValueError rule of contract section 2.2 for the DEM contact objects raises with the field named."""
    fn, match = INVALID[rule]
    with pytest.raises(ValueError, match=match):
        fn()


def test_check_spheres_accepts_inactive_zero_slots():
    """check_spheres only inspects active slots: an inactive slot with zero radius and mass is valid."""
    s = _spheres([[0.0, 0, 0], [3, 0, 0]], radius=[1.0, 0.0], mass=[1.0, 0.0], active=[True, False])
    check_spheres(s)
    assert float(s.radius[1]) == 0.0


def test_int_config_accepted():
    """Integer static parameters are coerced to float (beartype rejects int for float)."""
    law = LinearSpringDashpot(k_n=100, e=1)
    cm = ContactModel(normal=law, mu=1, gamma_t=0, mu_r=0, k_t_linear=40, walls=(PlaneWall((0, 0, 0), (0, 0, 1)),))
    hz = HertzMindlin(E=2, nu_p=0, alpha_T=0)
    for value in (law.k_n, law.e, cm.mu, cm.k_t_linear, hz.E, hz.nu_p, cm.walls[0].normal[2]):
        assert isinstance(value, float)
    assert damping_from_restitution(1, 1, 1) == 0.0


# --------------------------------------------------------------------------------------------
# abstractness, shape, dtype, jit, vmap, AD, retracing
# --------------------------------------------------------------------------------------------


def test_abstract_normal_law_not_instantiable():
    """AbstractNormalLaw declares force, potential and tangential_stiffness abstract."""
    law_cls: Any = AbstractNormalLaw  # bypass the static abstract-class check: the runtime TypeError is tested
    with pytest.raises(TypeError):
        law_cls()


def _wall_cluster_model(law):
    normal = LinearSpringDashpot(k_n=100.0, e=0.5) if law == "linear" else HertzMindlin(E=200.0, nu_p=0.3, alpha_T=0.3)
    walls = (PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0)),)
    return ContactModel(normal=normal, mu=0.3, gamma_t=0.5, mu_r=0.05, k_t_linear=40.0, walls=walls)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "law", [pytest.param("linear", marks=pytest.mark.slow), "hertz"]
)  # linear measured 29.4 s and 23.1 s (slow)
def test_shape_dtype_jit_vmap(law, dtype):
    """contact_forces keeps shapes and dtype (float32 stays float32); jit, vmap and eager agree; totals keep dtype."""
    cm = _wall_cluster_model(law)
    states = [
        _spheres(
            np.asarray(_cluster(5, seed=k).particles.positions),
            v=RNG.normal(size=(5, 3)),
            omega=RNG.normal(size=(5, 3)),
            radius=np.full(5, 0.4),
            n_walls=1,
            dtype=dtype,
        )
        for k in range(3)
    ]
    tag = str(np.dtype(dtype))

    def fn(s):
        return contact_forces(s, s.particles.velocities, s.omega, cm, jnp.asarray(0.01, dtype))

    eager = fn(states[0])
    jitted = eqx.filter_jit(fn)(states[0])
    batch = jax.tree.map(lambda *a: jnp.stack(a), *states)
    vm = jax.vmap(fn)(batch)
    shapes = {
        "force": (5, 3),
        "torque": (5, 3),
        "xi": (5, 5, 3),
        "xi_wall": (5, 1, 3),
        "theta_r": (5, 5, 3),
        "theta_r_wall": (5, 1, 3),
        "normal_force": (5, 5),
        "tangential_force": (5, 5, 3),
        "wall_normal_force": (5, 1),
        "wall_tangential_force": (5, 1, 3),
    }
    for name, shape in shapes.items():
        e, j, b = getattr(eager, name), getattr(jitted, name), getattr(vm, name)
        assert e.shape == shape
        assert e.dtype == dtype
        assert j.dtype == dtype
        assert b.shape == (3, *shape)
        assert_array_roundoff(j, e, n_ops=C_PAIR * 5, dtype=tag, label=f"{law}_{name}_jit_{tag}")
        assert_array_roundoff(b[0], e, n_ops=C_PAIR * 5, dtype=tag, label=f"{law}_{name}_vmap_{tag}")
    assert eager.sliding.shape == (5, 5)
    assert eager.sliding.dtype == jnp.bool_
    for f in (total_momentum, total_angular_momentum):
        assert f(states[0]).shape == (3,)
        assert f(states[0]).dtype == dtype
    assert potential_energy(states[0], cm).shape == ()
    assert potential_energy(states[0], cm).dtype == dtype


@pytest.mark.parametrize("law", ["linear", "hertz"])
def test_law_check_grads(law):
    """The normal laws are smooth inside contact (delta > 0): forward and reverse derivatives pass check_grads."""
    nl = LinearSpringDashpot(k_n=100.0, e=0.5) if law == "linear" else HertzMindlin(E=200.0, nu_p=0.3, alpha_T=0.3)
    j = jnp.asarray
    d, dd, r, m = j([0.05, 0.1, 0.2]), j([0.3, -0.2, 1.0]), j([0.5, 0.25, 1.0]), j([1.0, 0.5, 2.0])
    check_grads(lambda a, b, c, e: nl.force(j(a), j(b), j(c), j(e)), (d, dd, r, m), order=1, modes=["fwd", "rev"])
    check_grads(lambda a, c: nl.potential(j(a), j(c)), (d, r), order=1, modes=["fwd", "rev"])
    check_grads(lambda a, c: nl.tangential_stiffness(j(a), j(c)), (d, r), order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize(
    ("law", "mu"),
    [
        pytest.param("linear", 1.0, marks=pytest.mark.slow),  # measured 40.1 s (slow)
        ("linear", 0.0125),
        ("hertz", 1.0),
        ("hertz", 0.0125),
    ],
)
def test_contact_forces_check_grads(law, mu):
    """Inside one contact regime (stuck mu = 1, or sliding mu = 0.0125) the forces are smooth in x, v and omega."""
    s, _, _ = _pair(0.5)
    normal = LinearSpringDashpot(k_n=100.0, e=0.5) if law == "linear" else HertzMindlin(E=200.0, nu_p=0.3, alpha_T=0.3)
    cm = ContactModel(normal=normal, mu=mu, gamma_t=0.5, mu_r=10.0, k_t_linear=40.0, walls=())
    w = jnp.asarray([[0.1, 0.2, 0.3], [-0.2, 0.1, 0.4]])
    probe = _run(eqx.tree_at(lambda t: t.omega, s, w), cm)
    assert bool(probe.sliding[0, 1]) == (mu < 0.1)
    j = jnp.asarray

    def f(x, v, om):
        r = contact_forces(eqx.tree_at(lambda t: t.particles.positions, s, j(x)), j(v), j(om), cm, j(0.01))
        return jnp.concatenate([r.force.ravel(), r.torque.ravel(), r.xi.ravel(), r.theta_r.ravel()])

    check_grads(f, (s.particles.positions, s.particles.velocities, w), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    cm = _wall_cluster_model("hertz")

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s):
        return contact_forces(s, s.particles.velocities, s.omega, cm, jnp.asarray(0.01)).force

    outs = [run(_cluster(5, seed=k, n_walls=1)) for k in range(3)]
    for out in outs:
        assert bool(jnp.all(jnp.isfinite(out)))
