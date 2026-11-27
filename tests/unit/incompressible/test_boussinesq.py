"""Unit tests of cfdlab.incompressible.boussinesq (contract docs/design/phase-05.md sections 4.10 and 9).

Boussinesq natural convection (Spiegel and Veronis 1960, doi:10.1086/146849) on the MAC grid of Harlow and
Welch (1965), doi:10.1063/1.1761178, with the projection of Chorin (1968), doi:10.1090/S0025-5718-1968-0242392-2:
the conduction state is steady, stratified buoyancy is a discrete gradient, hand values of the buoyancy and
of the temperature flux, heat conservation, the hook split, design order 2 of the temperature equation, the
solenoidal basis and the Rayleigh-Benard growth rate (the Ra = 0 decay rate in closed form and the free-free
bracket around 27 pi^4 / 4, Chandrasekhar 1961, chapter II), the registry smoke case, and the D4 checklist.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import Dirichlet, NoSlip, Periodic
from cfdlab.bc.staggered import StaggeredScalarBC, StaggeredVelocityBC
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.boussinesq import (
    BOUSSINESQ_ROW,
    BoussinesqMAC,
    conduction_state,
    make_boussinesq,
    rb_growth_rate,
    solenoidal_basis,
)
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.testing.invariants import run_case
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff
from cfdlab.time.explicit import RK4

pytestmark = pytest.mark.unit

F64 = jnp.float64
PARAMS = {"Ra": 1.0e5, "Pr": 0.71}
RA_C_FREE = 27.0 * math.pi**4 / 4.0  # free-free onset, minimum of (pi^2 + k^2)^3 / k^2 at k = pi / sqrt 2


@eqx.filter_jit
def _rhs(m, s, params):
    return m.explicit_rhs(s, 0.0, params)


@eqx.filter_jit
def _part(m, s, params):
    return m.explicit_part(s, 0.0, params)


@eqx.filter_jit
def _hooks(m, s, params):
    return m.explicit_part(s, 0.0, params), m.implicit_linear(s, params), m.implicit_affine(0.0, params)


def _random(m, seed, dtype=F64):
    keys = jax.random.split(jax.random.key(seed), 3)
    shapes = (m.grid.measure("face0").shape, m.grid.measure("face1").shape, m.grid.shape)
    s = tuple(jax.random.normal(k, sh, dtype) for k, sh in zip(keys, shapes, strict=True))
    u = m.bc.apply_normal(s[:2], m.grid, 0.0, PARAMS)
    return (u[0], u[1], s[2])


def _cells(m):
    c = m.grid.coordinates("cell")
    return c[..., 0], c[..., 1]


def test_conduction_state_hand_value_and_steady():
    """Conduction: u = 0, T = 1 - y at the cell centres; its tendency vanishes to round-off (exact steady state)."""
    m = make_boussinesq(shape=(16, 12))
    s = conduction_state(m, PARAMS)
    _, y = _cells(m)
    assert float(jnp.max(jnp.abs(s[0])) + jnp.max(jnp.abs(s[1]))) == 0.0
    assert_array_roundoff(s[2], 1.0 - y, n_ops=4, dtype=F64, label="conduction_T")
    r = _rhs(m, s, PARAMS)
    rapr = PARAMS["Ra"] * PARAMS["Pr"]
    for d in range(2):
        val = float(jnp.max(jnp.abs(r[d])))
        assert_roundoff(val, scale=4 * rapr, n_ops=m.ops_per_step(), dtype=F64, label=f"conduction_u{d}")
    h = min(m.grid.spacing)
    assert_roundoff(float(jnp.max(jnp.abs(r[2]))), scale=4 / h**2, n_ops=40, dtype=F64, label="conduction_T_rate")


def test_stratified_rest_boussinesq():
    """Buoyancy depending on y only is a discrete gradient on the face1 unknowns: P removes it, u stays at rest."""
    m = make_boussinesq(shape=(16, 12), periodic_x=True)
    _, y = _cells(m)
    zero = conduction_state(m, PARAMS)
    s = (zero[0], zero[1], 1.0 - y + 0.3 * jnp.sin(math.pi * y))
    r = _rhs(m, s, PARAMS)
    rapr = PARAMS["Ra"] * PARAMS["Pr"]
    for d in range(2):
        val = float(jnp.max(jnp.abs(r[d])))
        assert_roundoff(val, scale=4 * rapr * 1.3, n_ops=m.ops_per_step(), dtype=F64, label=f"stratified_u{d}")
    assert float(jnp.max(jnp.abs(r[2]))) > 0.1  # the temperature itself diffuses (not a steady state)


def test_buoyancy_and_flux_hand_values():
    """Zero velocity: explicit_part of v is Ra Pr (T_j-1 + T_j)/2 on interior face1 points; uniform flow U advects T."""
    m = make_boussinesq(shape=(8, 6), periodic_x=True)
    x, y = _cells(m)
    temp = jnp.sin(x) * (1.0 + y)
    zero = conduction_state(m, PARAMS)
    e = _part(m, (zero[0], zero[1], temp), PARAMS)
    avg = 0.5 * (temp[:, :-1] + temp[:, 1:])
    rapr = PARAMS["Ra"] * PARAMS["Pr"]
    assert_array_roundoff(e[1][:, 1:-1], rapr * avg, n_ops=8, dtype=F64, label="buoyancy")
    assert float(jnp.max(jnp.abs(e[0]))) == 0.0
    assert float(jnp.max(jnp.abs(e[1][:, 0])) + jnp.max(jnp.abs(e[1][:, -1]))) == 0.0
    # uniform u_0 = U along the periodic axis: -d(U avg_x T)/dx = -U (T_E - T_W) / (2 h)
    u0 = jnp.full(m.grid.measure("face0").shape, 0.7)
    e = _part(m, (u0, zero[1], temp), PARAMS)
    h = m.grid.spacing[0]
    expected = -0.7 * (jnp.roll(temp, -1, axis=0) - jnp.roll(temp, 1, axis=0)) / (2 * h)
    assert_array_roundoff(e[2], expected, n_ops=12, dtype=F64, label="temperature_flux")


def test_heat_conservation_adiabatic():
    """Flux form: with periodic x and adiabatic, impermeable walls sum T V has zero rate for any (u, T)."""
    g = StaggeredGrid(shape=(8, 6), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, False), halo=1)
    per = (Periodic(), Periodic())
    wall = (NoSlip((0.0, 0.0)), NoSlip((0.0, 0.0)))
    pb = poisson_problem_for(g)
    flux0 = make_boussinesq().temperature_bc.rules[0][0]
    m = BoussinesqMAC(
        grid=g,
        bc=StaggeredVelocityBC(rules=(per, wall), order=2),
        temperature_bc=StaggeredScalarBC(rules=(per, (flux0, flux0)), order=2),
        projection=MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb)),
        form="skew",
        gravity_axis=1,
    )
    s = _random(m, 3)
    r = _rhs(m, s, PARAMS)
    rate = float(m.conserved_totals(r)[0])
    h = min(m.grid.spacing)
    umax = max(float(jnp.max(jnp.abs(a))) for a in s)
    scale = math.prod(m.grid.spacing) * 48 * (2 * umax**2 / h + 8 * umax / h**2)
    assert_roundoff(abs(rate), scale=scale, n_ops=2 * 48 + 40, dtype=F64, label="heat_rate")


def test_hooks_split():
    """explicit_rhs = (P(e_u + l_u + a_u), e_T + l_T + a_T); the Dirichlet lift of L T is 2 T_wall / h^2."""
    m = make_boussinesq(shape=(8, 6))
    s = _random(m, 4)
    r = _rhs(m, s, PARAMS)
    e, lin, aff = _hooks(m, s, PARAMS)
    pu = eqx.filter_jit(lambda p, a: p(a).velocity)(m.projection, (e[0] + lin[0] + aff[0], e[1] + lin[1] + aff[1]))
    for d in range(2):
        assert_array_roundoff(r[d], pu[d], n_ops=m.ops_per_step(), dtype=F64, label=f"split_u{d}")
    assert_array_roundoff(r[2], e[2] + lin[2] + aff[2], n_ops=40, dtype=F64, label="split_T")
    hy = m.grid.spacing[1]
    assert_array_roundoff(aff[2][:, 0], jnp.full(8, 2.0 / hy**2), n_ops=8, dtype=F64, label="lift_T_low")
    assert float(jnp.max(jnp.abs(aff[2][:, 1:]))) == 0.0
    assert float(jnp.max(jnp.abs(aff[0])) + jnp.max(jnp.abs(aff[1]))) == 0.0
    assert m.implicit_is_symmetric()
    assert m.velocity(s) == (s[0], s[1])
    assert m.with_velocity(s, (2 * s[0], 2 * s[1]))[2] is s[2]
    z = m.implicit_rhs(s, 0.0, PARAMS)
    assert all(float(jnp.max(jnp.abs(a))) == 0.0 for a in z)


def test_temperature_tendency_design_order_2():
    """Doubly periodic: T = cos y advected by Taylor-Green: dT/dt = -cos x sin^2 y - cos y at O(h^2)."""
    hs, errs = [], []
    for n in (16, 32, 64, 128):
        g = StaggeredGrid(shape=(n, n), lower=(0.0, 0.0), upper=(2 * math.pi,) * 2, periodic=(True, True), halo=1)
        per = (Periodic(), Periodic())
        pb = poisson_problem_for(g)
        m = BoussinesqMAC(
            grid=g,
            bc=StaggeredVelocityBC(rules=(per, per), order=2),
            temperature_bc=StaggeredScalarBC(rules=(per, per), order=2),
            projection=MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb)),
            form="skew",
            gravity_axis=1,
        )
        f0, f1 = g.coordinates("face0"), g.coordinates("face1")
        u = jnp.sin(f0[..., 0]) * jnp.cos(f0[..., 1])
        v = -jnp.cos(f1[..., 0]) * jnp.sin(f1[..., 1])
        x, y = _cells(m)
        r = _rhs(m, (u, v, jnp.cos(y)), {"Ra": 0.0, "Pr": 1.0})
        exact = -jnp.cos(x) * jnp.sin(y) ** 2 - jnp.cos(y)
        errs.append(float(jnp.max(jnp.abs(r[2] - exact))))
        hs.append(g.spacing[0])
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=2.0, label="T_order", n_ops_hint=4 * 400)


def _free_free(nx=8, ny=16):
    """Free-free Rayleigh-Benard box of one critical wavelength 2 pi / k, k = pi / sqrt 2 (periodic in x)."""
    width = 2 * math.pi / (math.pi / math.sqrt(2))
    return make_boussinesq(shape=(nx, ny), upper=(width, 1.0), periodic_x=True, free_slip=True)


def test_solenoidal_basis_properties():
    """Q^T Q = I, D Q = 0, and dim = n_vel - (N_cells - 1) - 1 (gradients and the mean flow removed)."""
    m = _free_free()
    q = np.asarray(solenoidal_basis(m, True))
    n_vel = 8 * 16 + 8 * 15
    assert q.shape == (n_vel, n_vel - (8 * 16 - 1) - 1)
    assert_roundoff(float(np.max(np.abs(q.T @ q - np.eye(q.shape[1])))), scale=1.0, n_ops=n_vel, dtype=F64, label="QtQ")
    assert_roundoff(float(np.max(np.abs(q[: 8 * 16].sum(axis=0)))), scale=16.0, n_ops=n_vel, dtype=F64, label="Q_mean")
    q_full = np.asarray(solenoidal_basis(m, False))
    assert q_full.shape[1] == q.shape[1] + 1
    zero = conduction_state(m, PARAMS)
    w = jnp.asarray(q[:, 3])
    u = zero[0].at[:, :].set(w[: 8 * 16].reshape(8, 16))
    v = zero[1].at[:, 1:-1].set(w[8 * 16 :].reshape(8, 15))
    div = float(jnp.max(jnp.abs(m.projection.divergence((u, v)))))
    assert_roundoff(div, scale=4 * float(jnp.max(jnp.abs(w))) / min(m.grid.spacing), n_ops=64, dtype=F64, label="DQ")


def test_rb_growth_rate_ra0_hand_value():
    """Ra = 0: the slowest mode is the horizontal shear cos(pi y), sigma = -Pr (4 / h^2) sin^2(pi h / 2)."""
    m = _free_free()
    q = solenoidal_basis(m, True)
    params = {"Ra": 0.0, "Pr": 0.71}
    sigma = float(rb_growth_rate(m, conduction_state(m, params), params, q))
    h = m.grid.spacing[1]
    expected = -0.71 * 4 / h**2 * math.sin(math.pi * h / 2) ** 2
    assert_roundoff(abs(sigma - expected), scale=abs(expected) + 8 / h**2, n_ops=400, dtype=F64, label="sigma_ra0")


def test_rb_growth_rate_brackets_free_free_onset():
    """Free-free onset Ra_c = 27 pi^4 / 4 (Rayleigh 1916): sigma < 0 at 0.9 Ra_c and > 0 at 1.1 Ra_c (8 x 16)."""
    m = _free_free()
    q = solenoidal_basis(m, True)
    sig = []
    for f in (0.9, 1.1):
        params = {"Ra": f * RA_C_FREE, "Pr": 0.71}
        sig.append(float(rb_growth_rate(m, conduction_state(m, params), params, q)))
    assert sig[0] < 0.0 < sig[1]


def test_conserved_totals_and_dt_hand_values():
    """Heat content of T = 1 on the unit square is 1; dt = min(h / (|U| + |V|), h^2 / (4 max(Pr, 1)))."""
    m = make_boussinesq(shape=(16, 16))
    s = conduction_state(m, PARAMS)
    one = (s[0], s[1], jnp.ones_like(s[2]))
    tot = m.conserved_totals(one)
    assert tot.shape == (1,)
    assert_roundoff(abs(float(tot[0]) - 1.0), scale=1.0, n_ops=256, dtype=F64, label="heat_content")
    h = m.grid.spacing[0]
    fast = (jnp.full_like(s[0], 100.0), jnp.full_like(s[1], -50.0), s[2])
    dt = float(m.max_stable_dt(fast, PARAMS))
    assert_roundoff(abs(dt - h / 150.0), scale=h, n_ops=8, dtype=F64, label="dt_adv")
    dt = float(m.max_stable_dt(s, {"Ra": 1.0, "Pr": 7.0}))
    assert_roundoff(abs(dt - h**2 / 28.0), scale=h**2, n_ops=8, dtype=F64, label="dt_diff")
    assert m.ops_per_step() == 4 * (60 + 4 * 8 + 8)


def _bad_config(rule):
    good = make_boussinesq(shape=(8, 8))
    kw = {
        "grid": good.grid,
        "bc": good.bc,
        "temperature_bc": good.temperature_bc,
        "projection": good.projection,
        "form": "skew",
        "gravity_axis": 1,
    }
    per = (Periodic(), Periodic())
    if rule == "grid_ndim":
        g3 = StaggeredGrid(shape=(4, 4, 4), lower=(0.0,) * 3, upper=(1.0,) * 3, periodic=(True,) * 3, halo=1)
        pb3 = poisson_problem_for(g3)
        kw["grid"] = g3
        kw["bc"] = StaggeredVelocityBC(rules=(per, per, per), order=2)
        kw["temperature_bc"] = StaggeredScalarBC(rules=(per, per, per), order=2)
        kw["projection"] = MACProjection(grid=g3, problem=pb3, solver=FFTPoissonSolver(pb3))
    elif rule == "velocity_rules":
        kw["bc"] = StaggeredVelocityBC(rules=(per, good.bc.rules[1]), order=2)
    elif rule == "temperature_rules":
        kw["temperature_bc"] = StaggeredScalarBC(rules=(per, good.temperature_bc.rules[1]), order=2)
    elif rule == "gravity_axis":
        kw["gravity_axis"] = 2
    elif rule == "projection_grid":
        kw["projection"] = make_boussinesq(shape=(8, 4)).projection
    else:
        side = good.temperature_bc.rules[0]
        tbc = StaggeredScalarBC(rules=(side, side), order=2)
        model = BoussinesqMAC(**{**kw, "temperature_bc": tbc})
        return lambda: conduction_state(model, PARAMS)
    return lambda: BoussinesqMAC(**kw)


MATCH = {
    "grid_ndim": "2D only",
    "velocity_rules": "bc axis 0",
    "temperature_rules": "temperature_bc axis 0",
    "gravity_axis": "gravity_axis",
    "projection_grid": "projection.grid",
    "conduction_not_dirichlet": "Dirichlet",
}


@pytest.mark.parametrize("rule", list(MATCH))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules: 2D, BC rules consistent with grid.periodic, gravity_axis in (0, 1)."""
    with pytest.raises(ValueError, match=MATCH[rule]):
        _bad_config(rule)()


@pytest.mark.slow
def test_float32_preserved_and_jit_matches_eager():
    """Dtype contract: a float32 state gives a float32 tendency; jit and eager agree to round-off (eager: 12 s)."""
    m = make_boussinesq(shape=(8, 8))
    s32 = _random(m, 5, jnp.float32)
    assert all(a.dtype == jnp.float32 for a in _rhs(m, s32, PARAMS))
    s = _random(m, 6)
    eager = m.explicit_rhs(s, 0.0, {"Ra": 10.0, "Pr": 0.71})
    jitted = _rhs(m, s, {"Ra": 10.0, "Pr": 0.71})
    for a, b in zip(jitted, eager, strict=True):
        assert_array_roundoff(a, b, n_ops=m.ops_per_step(), dtype=F64, label="jit_eager")


def test_vmap_matches_loop():
    """Batching over states with jax.vmap equals the per-state loop (shape contract under vmap)."""
    m = make_boussinesq(shape=(8, 6))
    states = [_random(m, 10 + k) for k in range(3)]
    batch = tuple(jnp.stack([st[c] for st in states]) for c in range(3))
    out = jax.jit(jax.vmap(lambda st: m.explicit_rhs(st, 0.0, PARAMS)))(batch)
    assert out[2].shape == (3, 8, 6)
    for k, st in enumerate(states):
        ref = _rhs(m, st, PARAMS)
        for c in range(3):
            assert_array_roundoff(out[c][k], ref[c], n_ops=m.ops_per_step(), dtype=F64, label="vmap")


def test_check_grads():
    """explicit_rhs is polynomial in (u, T, Ra) followed by the linear projection: fwd and rev derivatives."""
    m = make_boussinesq(shape=(6, 5))

    # check_grads perturbs with NumPy arrays; the jaxtyping hook requires jax.Array inputs
    @jax.jit
    def rhs(st, ra):
        return m.explicit_rhs(tuple(jnp.asarray(a) for a in st), 0.0, {"Ra": ra, "Pr": 0.71})

    check_grads(rhs, (_random(m, 8), 10.0), order=1, modes=["fwd", "rev"])


def test_no_retracing():
    """Repeated jitted calls with the same shapes and dtypes trace once."""
    m = make_boussinesq(shape=(8, 8))

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def rhs(st, ra):
        return m.explicit_rhs(st, 0.0, {"Ra": ra, "Pr": 0.71})

    for k in range(3):
        rhs(_random(m, 20 + k), jnp.asarray(1.0e3 + k))


def test_registry_smoke_case():
    """Section 9 row: 16 x 16 no-slip box, T = 1 low and 0 high, Ra 1e5, Pr 0.71, RK4, dt 1e-5, 50 steps."""
    case = BOUSSINESQ_ROW.smoke_case()
    m = case.model
    assert isinstance(m, BoussinesqMAC)
    assert isinstance(case.stepper, RK4)
    assert m.grid.shape == (16, 16)
    assert m.grid.periodic == (False, False)
    assert m.gravity_axis == 1
    assert (case.dt, case.n_steps) == (1.0e-5, 50)
    assert case.params == {"Ra": 1.0e5, "Pr": 0.71}
    assert isinstance(m.temperature_bc.rules[1][0], Dirichlet)
    assert isinstance(m.bc.rules[0][0], NoSlip)
    s1 = run_case(case, n_steps=2)
    for a, b in zip(s1, case.state0, strict=True):  # steady (P05-C10 runs the full 50-step check)
        assert_roundoff(float(jnp.max(jnp.abs(a - b))), scale=1.0, n_ops=2 * m.ops_per_step(), dtype=F64, label="smoke")
    assert float(case.objective(case.state0)) > 0.0
    assert BOUSSINESQ_ROW.metadata is BoussinesqMAC.metadata
    assert BOUSSINESQ_ROW.metadata.invariants == frozenset({"steady_state"})
    assert BOUSSINESQ_ROW.metadata.ad_modes == frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
