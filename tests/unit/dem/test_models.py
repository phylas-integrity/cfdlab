"""cfdlab.dem.models and cfdlab.dem.cases: the DEM models, contact-time helpers and case builders (contract 3.11).

Sections: forces (contact plus gravity), the explicit tendency, totals, ``ops_per_step``, ``max_stable_dt`` with the
linear and Hertz contact times, the case builders, ValueError rules, shape, dtype, jit, vmap, AD and retracing.
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.dem.cases import (
    elastic_box_gas,
    frictional_cluster,
    sliding_sphere,
    sphere_state,
    sphere_wall_impact,
    two_sphere_collision,
)
from cfdlab.dem.contact import (
    ContactModel,
    HertzMindlin,
    LinearSpringDashpot,
    PlaneWall,
    contact_forces,
    damping_from_restitution,
    total_angular_momentum,
    total_momentum,
)
from cfdlab.dem.integrators import DEMKDK
from cfdlab.dem.models import (
    AbstractDEMModel,
    HertzMindlinDEM,
    LinearDEM,
    hertz_contact_time,
    linear_contact_time,
)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

F64 = "float64"
C_PAIR = 240  # flops per contact pair, stated in cfdlab.dem.contact
FLOOR = PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))


def _linear_cm(k_n=100.0, e=0.5, mu=0.5, gamma_t=0.2, mu_r=0.1, k_t=40.0, walls=()):
    return ContactModel(
        normal=LinearSpringDashpot(k_n=k_n, e=e), mu=mu, gamma_t=gamma_t, mu_r=mu_r, k_t_linear=k_t, walls=walls
    )


def _hertz_cm(E=200.0, nu_p=0.3, alpha_T=0.3, mu=0.5, gamma_t=0.2, mu_r=0.1, walls=()):
    return ContactModel(
        normal=HertzMindlin(E=E, nu_p=nu_p, alpha_T=alpha_T),
        mu=mu,
        gamma_t=gamma_t,
        mu_r=mu_r,
        k_t_linear=None,
        walls=walls,
    )


def _pair(dtype=jnp.float64):
    """Two unequal spheres overlapping by 0.1 with sliding, spin and a third inactive slot."""
    x = [[0.0, 0.0, 0.0], [1.4, 0.1, 0.0], [5.0, 5.0, 5.0]]
    v = [[0.3, 0.2, 0.0], [-0.1, 0.0, 0.1], [9.0, 9.0, 9.0]]
    w = [[0.0, 0.5, 1.0], [0.2, 0.0, -0.3], [1.0, 1.0, 1.0]]
    s = sphere_state(x, v=v, omega=w, radius=[1.0, 0.5, 1.0], mass=[2.0, 1.0, 1.0], dtype=dtype)
    active = jnp.asarray([True, True, False])
    return eqx.tree_at(lambda q: q.particles.active, s, active)


# --------------------------------------------------------------------------------------------
# forces, tendency, totals
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("law", ["linear", "hertz"])
def test_forces_are_contact_plus_gravity(law):
    """Newton's second law input: forces = contact_forces(s, v, omega, dt) + m g on active slots (params["g"])."""
    cm = _linear_cm() if law == "linear" else _hertz_cm()
    model = LinearDEM(contact=cm, cap=3) if law == "linear" else HertzMindlinDEM(contact=cm, cap=3)
    s = _pair()
    g = jnp.asarray([0.0, -1.5, -9.81])
    res = model.forces(s, s.particles.velocities, s.omega, 0.01, {"g": g})
    ref = contact_forces(s, s.particles.velocities, s.omega, cm, 0.01)
    grav = np.asarray(s.mass)[:, None] * np.asarray(g)[None, :] * np.asarray([1.0, 1.0, 0.0])[:, None]
    assert_array_roundoff(res.force, np.asarray(ref.force) + grav, n_ops=4, dtype=F64, label="forces_gravity")
    assert_array_roundoff(res.torque, ref.torque, n_ops=1, dtype=F64, label="forces_torque")
    assert_array_roundoff(res.xi, ref.xi, n_ops=1, dtype=F64, label="forces_xi")
    no_g = model.forces(s, s.particles.velocities, s.omega, 0.01, {})
    assert_array_roundoff(no_g.force, ref.force, n_ops=1, dtype=F64, label="forces_default_g")
    assert float(jnp.max(jnp.abs(ref.force[:2]))) > 0.1  # the pair is in contact (non-vacuous)


def test_explicit_rhs_tendency():
    """ds/dt = (v, F/m, T/I) on active slots; radii, masses, volumes and history get zero tendencies, dt = 0 forces."""
    model = LinearDEM(contact=_linear_cm(), cap=3)
    s = _pair()
    g = jnp.asarray([0.0, 0.0, -2.0])
    d = model.explicit_rhs(s, 0.0, {"g": g})
    res = model.forces(s, s.particles.velocities, s.omega, 0.0, {"g": g})
    act = np.asarray([1.0, 1.0, 0.0])[:, None]
    assert_array_roundoff(
        d.particles.positions, np.asarray(s.particles.velocities) * act, n_ops=1, dtype=F64, label="rhs_x"
    )
    acc = np.asarray(res.force) / np.asarray([2.0, 1.0, 1.0])[:, None] * act
    assert_array_roundoff(d.particles.velocities, acc, n_ops=2, dtype=F64, label="rhs_v")
    inertia = 0.4 * np.asarray([2.0, 1.0, 1.0]) * np.asarray([1.0, 0.5, 1.0]) ** 2
    assert_array_roundoff(
        d.omega, np.asarray(res.torque) / inertia[:, None] * act, n_ops=2, dtype=F64, label="rhs_omega"
    )
    for leaf in (d.radius, d.mass, d.inertia, d.xi, d.xi_wall, d.theta_r, d.theta_r_wall, d.particles.volumes):
        assert not bool(jnp.any(leaf != 0))
    assert bool(jnp.all(d.particles.active == s.particles.active))
    zero = model.implicit_rhs(s, 0.0, {})
    assert all(not bool(jnp.any(a != 0)) for a in jax.tree.leaves(eqx.filter(zero, eqx.is_inexact_array)))
    assert float(jnp.max(jnp.abs(d.particles.velocities))) > 0.1


def test_gravity_only_free_sphere():
    """Free fall: a sphere with no contact has acceleration exactly g and zero angular acceleration."""
    model = LinearDEM(contact=_linear_cm(), cap=1)
    s = sphere_state([[0.0, 0.0, 3.0]], v=[[1.0, 0.0, 0.0]], omega=[[0.0, 2.0, 0.0]], radius=0.5, mass=3.0)
    d = model.explicit_rhs(s, 0.0, {"g": jnp.asarray([0.0, 0.0, -9.81])})
    assert_array_roundoff(d.particles.velocities, [[0.0, 0.0, -9.81]], n_ops=2, dtype=F64, label="free_fall")
    assert not bool(jnp.any(d.omega != 0))


def test_conserved_totals_and_ops():
    """conserved_totals = (sum m v, sum m x x v + I omega); ops_per_step = c_pair cap (cap + n_walls)."""
    model = HertzMindlinDEM(contact=_hertz_cm(walls=(FLOOR,)), cap=3)
    s = _pair()
    tot = model.conserved_totals(s)
    assert tot.shape == (6,)
    expect = np.concatenate([np.asarray(total_momentum(s)), np.asarray(total_angular_momentum(s))])
    assert_array_roundoff(tot, expect, n_ops=1, dtype=F64, label="totals")
    assert_array_roundoff(tot[:3], [2 * 0.3 - 0.1, 2 * 0.2, 0.1], n_ops=4, dtype=F64, label="momentum_hand")
    assert model.ops_per_step() == C_PAIR * 3 * (3 + 1)
    assert LinearDEM(contact=_linear_cm(), cap=8).ops_per_step() == C_PAIR * 64


# --------------------------------------------------------------------------------------------
# contact times and max_stable_dt
# --------------------------------------------------------------------------------------------


def _hertz_tc_hand(e_star, r_eff, m_eff, v0):
    """t_c = 2 (delta_max / v0) int_0^1 (1 - s^(5/2))^(-1/2) ds, delta_max = (15 m* v0^2 / (16 E* sqrt(R*)))^(2/5)."""
    with mpmath.workdps(30):  # 30 digits (contract section 8, P09-C07): the endpoint singularity needs them
        quad: Any = mpmath.quad(lambda s: (1 - s ** mpmath.mpf(2.5)) ** mpmath.mpf(-0.5), [0, 1])
        integral = float(quad)
    d_max = (15.0 * m_eff * v0**2 / (16.0 * e_star * math.sqrt(r_eff))) ** 0.4
    return 2.0 * d_max / v0 * integral


@pytest.mark.parametrize("e", [1.0, 0.5, 0.1])
def test_linear_contact_time(e):
    """Damped linear contact (m* y'' + eta y' + k y = 0) ends at t_c = pi / omega_d = sqrt(m*/k) sqrt(pi^2 + ln^2 e)."""
    k, m = 1e3, 0.5
    tc = linear_contact_time(k, e, m)
    eta = damping_from_restitution(e, k, m)
    omega_d = math.sqrt(k / m - (eta / (2 * m)) ** 2)
    assert_roundoff(tc - math.pi / omega_d, scale=tc, n_ops=20, dtype=F64, label=f"linear_tc_{e}")
    closed = math.sqrt(m / k) * math.sqrt(math.pi**2 + math.log(e) ** 2)
    assert_roundoff(tc - closed, scale=tc, n_ops=20, dtype=F64, label=f"linear_tc_closed_{e}")


def test_hertz_contact_time():
    """Hertz (1882) contact time: 2.868266 for R* = m* = E* = v0 = 1 (mpmath quadrature), t_c ~ v0^(-1/5)."""
    tc = float(hertz_contact_time(1.0, 1.0, 1.0, 1.0))
    assert_roundoff(tc - _hertz_tc_hand(1.0, 1.0, 1.0, 1.0), scale=tc, n_ops=40, dtype=F64, label="hertz_tc_unit")
    assert round(tc, 6) == 2.868266  # the printed six-decimal value of contract section 8 (P09-C07)
    t2 = float(hertz_contact_time(1e3, 0.05, 0.5, 3.0))
    assert_roundoff(t2 - _hertz_tc_hand(1e3, 0.05, 0.5, 3.0), scale=t2, n_ops=40, dtype=F64, label="hertz_tc_gas")
    ratio = float(hertz_contact_time(1.0, 1.0, 1.0, 0.1)) / tc
    assert_roundoff(ratio - 10.0**0.2, scale=ratio, n_ops=40, dtype=F64, label="hertz_tc_scaling")


def test_max_stable_dt_linear():
    """Linear bound 0.1 min pi sqrt(m*/k_n) over active pairs and sphere-wall pairs (m* = m_i at a wall)."""
    s = _pair()
    dt = float(LinearDEM(contact=_linear_cm(k_n=100.0), cap=3).max_stable_dt(s, {}))
    assert_roundoff(dt - 0.1 * math.pi * math.sqrt((2.0 / 3.0) / 100.0), scale=dt, n_ops=10, dtype=F64, label="dt_lin")
    s1 = sphere_state([[0.0, 0.0, 2.0]], radius=1.0, mass=0.4, n_walls=1)  # one sphere: only the wall pair
    dtw = float(LinearDEM(contact=_linear_cm(k_n=100.0, walls=(FLOOR,)), cap=1).max_stable_dt(s1, {}))
    assert_roundoff(dtw - 0.1 * math.pi * math.sqrt(0.4 / 100.0), scale=dtw, n_ops=10, dtype=F64, label="dt_lin_w")


def test_max_stable_dt_hertz():
    """Hertz bound t_c(R*, m*, v_max) / 20 minimised over pairs, v_max the largest relative speed of active slots."""
    s = _pair()
    model = HertzMindlinDEM(contact=_hertz_cm(E=2.0, nu_p=0.3), cap=3)
    dt = float(model.max_stable_dt(s, {}))
    v0 = math.sqrt(0.4**2 + 0.2**2 + 0.1**2)
    expect = _hertz_tc_hand(2.0 / (2.0 * (1.0 - 0.09)), 1.0 / 3.0, 2.0 / 3.0, v0) / 20.0
    assert_roundoff(dt - expect, scale=dt, n_ops=60, dtype=F64, label="dt_hertz")


def test_max_stable_dt_without_pairs_is_infinite():
    """One active sphere and no walls: no contact can form, so no step bound (inf)."""
    s = sphere_state([[0.0, 0.0, 0.0]], v=[[1.0, 0.0, 0.0]], radius=1.0, mass=1.0)
    assert math.isinf(float(LinearDEM(contact=_linear_cm(), cap=1).max_stable_dt(s, {})))
    assert math.isinf(float(HertzMindlinDEM(contact=_hertz_cm(), cap=1).max_stable_dt(s, {})))


# --------------------------------------------------------------------------------------------
# case builders
# --------------------------------------------------------------------------------------------


def test_sphere_state_layout():
    """sphere_state: I = 2/5 m R^2, volumes pi d^3 / 6, zero history of shape (cap, cap, 3) and (cap, n_walls, 3)."""
    s = sphere_state([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], radius=[0.5, 0.25], mass=[2.0, 1.0], n_walls=2, cap=4)
    assert s.particles.positions.shape == (4, 3)
    assert (np.asarray(s.particles.active) == [True, True, False, False]).all()
    assert_array_roundoff(s.inertia[:2], [0.4 * 2.0 * 0.25, 0.4 * 1.0 * 0.0625], n_ops=3, dtype=F64, label="inertia")
    vol = np.pi * (2 * np.asarray([0.5, 0.25])) ** 3 / 6
    assert_array_roundoff(s.particles.volumes[:2], vol, n_ops=4, dtype=F64, label="volumes")
    assert (s.xi.shape, s.theta_r.shape, s.xi_wall.shape, s.theta_r_wall.shape) == ((4, 4, 3),) * 2 + ((4, 2, 3),) * 2
    assert not bool(jnp.any(s.xi != 0))
    assert not bool(jnp.any(s.omega != 0))
    assert s.radius.dtype == jnp.float64


def test_two_sphere_collision_builder():
    """Head-on pair touching at t = 0 (delta = 0) with approach speed v0 and zero total momentum."""
    s = two_sphere_collision(2.0, radius=0.5, mass=3.0)
    x, v = np.asarray(s.particles.positions), np.asarray(s.particles.velocities)
    assert np.linalg.norm(x[1] - x[0]) == 1.0
    n = (x[1] - x[0]) / np.linalg.norm(x[1] - x[0])
    assert float((v[0] - v[1]) @ n) == 2.0
    assert not bool(jnp.any(total_momentum(s) != 0))
    assert s.xi_wall.shape == (2, 0, 3)


def test_sphere_wall_impact_builder():
    """A sphere touching the floor z = 0 (delta = 0) moving into it at speed v0; one wall slot of history."""
    s, walls = sphere_wall_impact(0.1, radius=1.0, mass=1.0)
    assert walls == (FLOOR,)
    assert float(s.particles.positions[0, 2]) == 1.0
    assert (np.asarray(s.particles.velocities[0]) == [0.0, 0.0, -0.1]).all()
    assert s.xi_wall.shape == (1, 1, 3)


def test_sliding_sphere_case():
    """Section 8 P09-C09 setup: F_n = m g at the equilibrium overlap, k_t = 2/7 k_n, dt = 2 pi sqrt(m/k_n) / 50."""
    case = sliding_sphere(50)
    model = case.model
    assert isinstance(model, LinearDEM)
    assert isinstance(case.stepper, DEMKDK)
    R, m, g = 0.01, 2500.0 * 4.0 * math.pi * 0.01**3 / 3.0, 9.81
    k_n = 1e3 * m * g / R
    cm = model.contact
    law: Any = cm.normal  # LinearSpringDashpot (checked by LinearDEM)
    assert (law.k_n, law.e, cm.mu, cm.mu_r, cm.walls) == (k_n, 1.0, 0.3, 0.0, (FLOOR,))
    k_t = 2.0 / 7.0 * k_n
    assert cm.k_t_linear == k_t
    assert cm.gamma_t == 2.0 * 0.5 * math.sqrt(k_t * 2.0 / 7.0 * m)
    s = case.state0
    d_eq = m * g / k_n
    assert float(s.particles.positions[0, 2]) == R - d_eq
    assert (np.asarray(s.particles.velocities[0]) == [1.0, 0.0, 0.0]).all()
    assert case.dt == 2.0 * math.pi * math.sqrt(m / k_n) / 50
    a = R - d_eq / 2
    t_star = 1.0 / (0.3 * g * (1.0 + m * a * a / (0.4 * m * R * R)))
    assert case.n_steps == math.ceil(3.0 * t_star / case.dt)
    assert (np.asarray(case.params["g"]) == [0.0, 0.0, -g]).all()
    f = model.forces(s, s.particles.velocities, s.omega, 0.0, case.params)
    # F_n = k_n (R - z) cancels terms of size k_n R (the round-off scale rule), 1e3 times m g
    assert_roundoff(float(f.wall_normal_force[0, 0]) - m * g, scale=k_n * R, n_ops=4, dtype=F64, label="sliding_fn")


def test_frictional_cluster_builder():
    """Section 4 cluster: lattice {0.25, 0.75}^3 scaled by 0.35 about 0.5, v = -4 (x - 0.5) + 0.5 N, spin N."""
    s = frictional_cluster(8, 1)
    rng = np.random.default_rng(1)
    k = np.asarray([0.25, 0.75])
    x0 = np.stack(np.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3)
    x = 0.5 + 0.35 * (x0 - 0.5)
    v = -4.0 * (x - 0.5) + 0.5 * rng.standard_normal((8, 3))
    w = rng.standard_normal((8, 3))
    assert (np.asarray(s.particles.positions) == x).all()
    assert (np.asarray(s.particles.velocities) == v).all()
    assert (np.asarray(s.omega) == w).all()
    assert (np.asarray(s.radius) == 0.1).all()
    assert (np.asarray(s.mass) == 1.0).all()
    assert s.xi_wall.shape == (8, 0, 3)


def test_elastic_box_gas_builder():
    """Section 8 P09-C08 gas: lattice + 0.03 N positions then N velocities (default_rng(0)), six walls, E(0) 9.882."""
    s, walls = elastic_box_gas(8, 0)
    assert len(walls) == 6
    assert s.xi_wall.shape == (8, 6, 3)
    ke = 0.5 * float(jnp.sum(s.particles.velocities**2))
    assert round(ke, 3) == 9.882  # contract section 8 P09-C08 prints E(0) = 9.882
    x = np.asarray(s.particles.positions)
    assert (x > 0.1).all()
    assert (x < 0.9).all()


# --------------------------------------------------------------------------------------------
# ValueError rules, int config, abstract class
# --------------------------------------------------------------------------------------------

INVALID = {
    "linear_needs_linear_law": (lambda: LinearDEM(contact=_hertz_cm(), cap=2), "contact"),
    "hertz_needs_hertz_law": (lambda: HertzMindlinDEM(contact=_linear_cm(), cap=2), "contact"),
    "linear_cap": (lambda: LinearDEM(contact=_linear_cm(), cap=0), "cap"),
    "hertz_cap": (lambda: HertzMindlinDEM(contact=_hertz_cm(), cap=0), "cap"),
    "cluster_not_cube": (lambda: frictional_cluster(7, 0), "n"),
    "gas_not_cube": (lambda: elastic_box_gas(9, 0), "n"),
    "collision_radius": (lambda: two_sphere_collision(1.0, radius=0.0), "radius"),
    "impact_mass": (lambda: sphere_wall_impact(1.0, mass=-1.0), "mass"),
    "sliding_steps": (lambda: sliding_sphere(0), "steps_per_period"),
    "state_cap": (lambda: sphere_state([[0.0, 0.0, 0.0]] * 3, radius=1.0, mass=1.0, cap=2), "cap"),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Section 2.2: LinearDEM and HertzMindlinDEM reject a contact law that is not theirs; stricter builder rules."""
    build, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        build()


def test_int_config_accepted():
    """Integer static parameters (cap, law constants, builder arguments) are accepted and coerced."""
    cm = ContactModel(normal=LinearSpringDashpot(k_n=1000, e=1), mu=1, gamma_t=0, mu_r=0, k_t_linear=200, walls=())
    model = LinearDEM(contact=cm, cap=8)
    assert model.cap == 8
    law: Any = model.contact.normal
    assert law.k_n == 1000.0
    s = two_sphere_collision(1, radius=1, mass=2)
    assert s.radius.dtype == jnp.float64
    s2, _ = sphere_wall_impact(1, radius=1, mass=1)
    assert float(s2.particles.velocities[0, 2]) == -1.0


def test_abstract_dem_model_not_instantiable():
    """AbstractDEMModel keeps contact and cap abstract (and the metadata ClassVar), so it cannot be built."""
    with pytest.raises(TypeError):
        AbstractDEMModel()  # pyright: ignore[reportAbstractUsage, reportCallIssue]  # why: checks the abstract guard


# --------------------------------------------------------------------------------------------
# shape, dtype, jit, vmap, AD, retracing
# --------------------------------------------------------------------------------------------


# slow from loaded timings (Phase 09 amendment 1 ruling): linear-f64 72.4 s, linear-f32 21.2 s, hertz-f32 13.1 s,
# hertz-f64 22.1 s
@pytest.mark.slow
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("law", ["linear", "hertz"])
def test_shape_dtype_jit_vmap(law, dtype):
    """explicit_rhs keeps shapes and dtype (float32 stays float32); jit and vmap agree with eager evaluation."""
    cm = _linear_cm() if law == "linear" else _hertz_cm()
    model = LinearDEM(contact=cm, cap=3) if law == "linear" else HertzMindlinDEM(contact=cm, cap=3)
    s = _pair(dtype)
    eager = model.explicit_rhs(s, 0.0, {})
    jitted = eqx.filter_jit(model.explicit_rhs)(s, 0.0, {})
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted), strict=True):
        assert a.shape == b.shape
        assert a.dtype == b.dtype
        if a.size and jnp.issubdtype(a.dtype, jnp.floating):
            assert a.dtype == dtype
            assert_array_roundoff(b, a, n_ops=C_PAIR * 9, dtype=str(jnp.dtype(dtype)), label=f"jit_{law}")
    assert model.conserved_totals(s).dtype == dtype
    assert jnp.asarray(model.max_stable_dt(s, {})).dtype == dtype
    batch = jax.tree.map(lambda a: jnp.stack([a, a]), s)
    vm = eqx.filter_vmap(lambda q: model.explicit_rhs(q, 0.0, {}))(batch)
    assert vm.particles.velocities.shape == (2, 3, 3)
    assert_array_roundoff(
        vm.particles.velocities[1],
        eager.particles.velocities,
        n_ops=C_PAIR * 9,
        dtype=str(jnp.dtype(dtype)),
        label=f"vmap_{law}",
    )


@pytest.mark.slow  # linear 69.5 s, hertz 45.7 s loaded (Phase 09 amendment 1 ruling)
@pytest.mark.parametrize("law", ["linear", "hertz"])
def test_explicit_rhs_check_grads(law):
    """Inside one contact regime the tendency is smooth in positions and velocities: check_grads fwd and rev."""
    cm = _linear_cm(mu=10.0, mu_r=10.0) if law == "linear" else _hertz_cm(mu=10.0, mu_r=10.0)  # stuck regime
    model = LinearDEM(contact=cm, cap=3) if law == "linear" else HertzMindlinDEM(contact=cm, cap=3)
    s = _pair()

    def f(x, v):
        x, v = jnp.asarray(x), jnp.asarray(v)  # check_grads perturbs with NumPy arrays
        p = eqx.tree_at(lambda c: (c.positions, c.velocities), s.particles, (x, v))
        d = model.explicit_rhs(eqx.tree_at(lambda q: q.particles, s, p), 0.0, {})
        return d.particles.velocities, d.omega

    check_grads(f, (s.particles.positions, s.particles.velocities), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted explicit_rhs calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    model = LinearDEM(contact=_linear_cm(), cap=3)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def rhs(s):
        return model.explicit_rhs(s, 0.0, {})

    s = _pair()
    rhs(s)
    rhs(eqx.tree_at(lambda q: q.particles.velocities, s, s.particles.velocities * 2.0))


def test_max_approach_speed():
    """Largest normal approach speed (v_i - v_j) . n_ij: v0 for the head-on pair, negative when separating."""
    from cfdlab.dem.cases import max_approach_speed

    assert max_approach_speed(two_sphere_collision(2.0, radius=0.5, mass=1.0)) == 2.0
    assert max_approach_speed(two_sphere_collision(-1.0)) == -1.0
    with pytest.raises(ValueError, match="2 active"):
        max_approach_speed(sphere_state([[0.0, 0.0, 0.0]], radius=1.0, mass=1.0))
