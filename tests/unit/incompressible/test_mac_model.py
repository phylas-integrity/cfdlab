"""Unit tests of cfdlab.incompressible.mac_model (contract docs/design/phase-05.md sections 4.4 and 9).

Projected method-of-lines Navier-Stokes on the MAC grid of Harlow and Welch (1965), doi:10.1063/1.1761178,
with the projection of Chorin (1968), doi:10.1090/S0025-5718-1968-0242392-2, and the convection forms of
Morinishi et al. (1998), doi:10.1006/jcph.1998.5962: momentum conservation, translation equivariance, the
energy identity, the hook split, wall boundary data, design order 2 on Taylor-Green (Taylor and Green 1937,
doi:10.1098/rspa.1937.0036), the registry smoke case, and the D4 checklist (dtype, jit, vmap, check_grads,
retracing, invalid configuration).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import NoSlip, Periodic
from cfdlab.bc.staggered import FreeSlip, StaggeredVelocityBC
from cfdlab.core.field import make_field
from cfdlab.fd.mac import mac_curl_potential
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.base import ConstantBodyForce
from cfdlab.incompressible.mac_model import MAC_ROW, MACNavierStokes, make_mac
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.testing.invariants import run_case
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff
from cfdlab.time.explicit import RK4
from cfdlab.verification.exact.incompressible import on_faces, taylor_green

pytestmark = pytest.mark.unit

TWO_PI = 2.0 * math.pi
F64 = jnp.float64
FORMS = ("divergence", "advective", "skew")


@eqx.filter_jit
def _rhs(m, u, params):
    return m.explicit_rhs(u, 0.0, params)


@eqx.filter_jit
def _part(m, u, params):
    return m.explicit_part(u, 0.0, params)


@eqx.filter_jit
def _lin(m, u, params):
    return m.implicit_linear(u, params)


@eqx.filter_jit
def _aff(m, params):
    return m.implicit_affine(0.0, params)


@eqx.filter_jit
def _pressure(m, u, params):
    return m.pressure(u, 0.0, params)


def _wall_model(n=(12, 10), order=2, lid=1.0, form="skew", upper=(1.0, 1.0), forcing=()):
    """Lid-driven box: no-slip walls on axis 0, a moving no-slip lid on the high side of axis 1."""
    g = StaggeredGrid(shape=n, lower=(0.0, 0.0), upper=upper, periodic=(False, False), halo=max(1, order // 2))
    wall = NoSlip((0.0, 0.0))
    bc = StaggeredVelocityBC(rules=((wall, wall), (wall, NoSlip((lid, 0.0)))), order=order)
    pb = poisson_problem_for(g)
    proj = MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))
    return MACNavierStokes(grid=g, bc=bc, projection=proj, forcing=forcing, form=form)


def _random(m, seed, dtype=F64):
    keys = jax.random.split(jax.random.key(seed), 2)
    return tuple(jax.random.normal(k, m.grid.measure(("face0", "face1")[d]).shape, dtype) for d, k in enumerate(keys))


def _solenoidal(m, seed):
    """Discretely divergence-free periodic velocity: the MAC curl of a random node streamfunction."""
    psi = jax.random.normal(jax.random.key(seed), m.grid.measure("node").shape, F64)
    u, v = mac_curl_potential(make_field(psi[..., None], m.grid, "node", ("psi",)))
    return (u.data[..., 0], v.data[..., 0])


def _wsum_abs(m, a):
    """Return the W-weighted magnitudes ``sum_W |a_d|`` per component (round-off scale of a momentum total)."""
    w = math.prod(m.grid.spacing)
    return [w * float(jnp.sum(jnp.abs(x))) for x in a]


def test_constant_body_force_hand_value():
    """Zero velocity with force (1, -2): r = f is constant, hence solenoidal, and P f = f (Helmholtz-Hodge)."""
    m = make_mac(shape=(8, 6), forcing=(ConstantBodyForce(),))
    zero = tuple(jnp.zeros(m.grid.measure(f).shape) for f in ("face0", "face1"))
    r = _rhs(m, zero, {"nu": 0.1, "force": (1.0, -2.0)})
    assert_array_roundoff(r[0], jnp.ones_like(r[0]), n_ops=m.ops_per_step() // 4, dtype=F64, label="force_u")
    assert_array_roundoff(r[1], -2.0 * jnp.ones_like(r[1]), n_ops=m.ops_per_step() // 4, dtype=F64, label="force_v")
    p = _pressure(m, zero, {"nu": 0.1, "force": (1.0, -2.0)})
    assert_roundoff(float(jnp.max(jnp.abs(p))), scale=2.0 * TWO_PI, n_ops=48, dtype=F64, label="force_pressure")


@pytest.mark.parametrize("form", FORMS)
def test_mac_skew_momentum_conserved(form):
    """Periodic momentum conservation: sum_W of the projected tendency vanishes for solenoidal u (all forms)."""
    m = make_mac(shape=(16, 12), form=form)
    u = _solenoidal(m, 3)
    r = _rhs(m, u, {"nu": 0.05})
    tot = np.asarray(m.conserved_totals(r))
    # scale: the summed magnitudes of the convective products, bounded by 4 max|u|^2 / h per face, W-summed
    umax = max(float(jnp.max(jnp.abs(a))) for a in u)
    scale = 4.0 * umax**2 / min(m.grid.spacing) * TWO_PI**2 + sum(_wsum_abs(m, r))
    for d in range(2):
        assert_roundoff(abs(float(tot[d])), scale=scale, n_ops=m.ops_per_step(), dtype=F64, label=f"momentum_{d}")


def test_mac_momentum_drift_over_50_rk4_steps():
    """Fully discrete momentum conservation of the skew smoke configuration over 50 RK4 steps (section 10)."""
    case = MAC_ROW.smoke_case()
    m = case.model
    t0 = np.asarray(m.conserved_totals(case.state0))
    t1 = np.asarray(m.conserved_totals(run_case(case, n_steps=50)))
    scale = sum(_wsum_abs(m, case.state0))
    assert_roundoff(
        float(np.max(np.abs(t1 - t0))), scale=scale, n_ops=50 * m.ops_per_step(), dtype=F64, label="drift50"
    )


def test_mac_translation():
    """Periodic shift equivariance of the semi-discrete operator: roll(F(u)) = F(roll(u)) to round-off."""
    m = make_mac(shape=(16, 12))
    u = _random(m, 5)
    params = {"nu": 0.07}

    def roll(a, k=1):
        return tuple(jnp.roll(x, k, axis=0) for x in a)

    a = roll(_rhs(m, u, params))
    b = _rhs(m, roll(u), params)
    for x, y in zip(a, b, strict=True):
        assert_array_roundoff(y, x, n_ops=m.ops_per_step(), dtype=F64, label="translation")


@pytest.mark.parametrize("form", FORMS)
def test_energy_identity_solenoidal(form):
    """dE/dt = <u, P r>_W = -nu enstrophy + <u, f>_W for solenoidal u (summation by parts, P self-adjoint)."""
    m = make_mac(shape=(16, 12), form=form, forcing=(ConstantBodyForce(),))
    u = m.boost(_solenoidal(m, 7), (0.4, -0.3))
    params = {"nu": 0.05, "force": (0.2, 0.7)}
    r = _rhs(m, u, params)
    rate = float(jax.jvp(m.kinetic_energy, (u,), (r,))[1])
    budget = m.energy_budget(u, 0.0, params)
    terms = [float(v) for v in budget.terms.values()]
    assert set(budget.terms) == {"dissipation", "forcing"}
    w = math.prod(m.grid.spacing)
    forcing = w * (0.2 * float(jnp.sum(u[0])) + 0.7 * float(jnp.sum(u[1])))
    assert_roundoff(
        abs(float(budget.terms["forcing"]) - forcing), scale=sum(_wsum_abs(m, u)), n_ops=400, dtype=F64, label="forcing"
    )
    assert float(budget.terms["dissipation"]) < 0.0
    assert_roundoff(
        abs(rate - sum(terms)),
        scale=float(budget.scale) + sum(abs(t) for t in terms),
        n_ops=m.ops_per_step(),
        dtype=F64,
        label=f"energy_identity_{form}",
    )


def test_skew_energy_identity_nonsolenoidal_convection():
    """Skew form: <u, C_skew(u)>_W = 0 for every u, so <u, explicit_part(u)>_W = 0 without viscosity or force."""
    m = make_mac(shape=(16, 12))
    u = _random(m, 9)
    e = _part(m, u, {"nu": 0.0})
    val = float(m.projection.inner(u, e))
    assert_roundoff(abs(val), scale=float(m.projection.inner_abs(u, e)), n_ops=2 * 16 * 12 * 2, dtype=F64, label="skew")


def test_hooks_split_and_linearity_on_walls():
    """Lid-driven box: explicit_rhs = P(explicit_part + implicit_linear + implicit_affine); L_0 is linear."""
    m = _wall_model()
    params = {"nu": 0.1}
    u = m.bc.apply_normal(_random(m, 11), m.grid, 0.0, params)
    w = m.bc.apply_normal(_random(m, 12), m.grid, 0.0, params)
    r = _rhs(m, u, params)
    parts = [_part(m, u, params), _lin(m, u, params), _aff(m, params)]
    pr = m.projection(tuple(a + b + c for a, b, c in zip(*parts, strict=True))).velocity
    for x, y in zip(r, pr, strict=True):
        assert_array_roundoff(x, y, n_ops=m.ops_per_step(), dtype=F64, label="hook_split")
    lin = _lin(m, tuple(2.0 * a - 3.0 * b for a, b in zip(u, w, strict=True)), params)
    ref = tuple(2.0 * a - 3.0 * b for a, b in zip(_lin(m, u, params), _lin(m, w, params), strict=True))
    for x, y in zip(lin, ref, strict=True):
        assert_array_roundoff(x, y, n_ops=40, dtype=F64, label="L0_linear")
    # the moving lid is the only boundary datum: the lift is nonzero on the top row of u_0 only
    aff = _aff(m, params)
    h1 = m.grid.spacing[1]
    assert_array_roundoff(
        aff[0][1:-1, -1], jnp.full(aff[0].shape[0] - 2, 2.0 * 0.1 / h1**2), n_ops=8, dtype=F64, label="lift"
    )
    assert float(jnp.max(jnp.abs(aff[0][:, :-1]))) == 0.0
    assert float(jnp.max(jnp.abs(aff[1]))) == 0.0


def test_wall_boundary_faces_and_divergence():
    """Wall axes: boundary-data faces have zero tendency and D(explicit_rhs) = 0 to the solver residual."""
    m = _wall_model()
    params = {"nu": 0.1}
    u = m.bc.apply_normal(_random(m, 13), m.grid, 0.0, params)
    r = _rhs(m, u, params)
    assert float(jnp.max(jnp.abs(r[0][0, :])) + jnp.max(jnp.abs(r[0][-1, :]))) == 0.0
    assert float(jnp.max(jnp.abs(r[1][:, 0])) + jnp.max(jnp.abs(r[1][:, -1]))) == 0.0
    raw = _part(m, u, params)
    div = float(jnp.max(jnp.abs(m.projection.divergence(r))))
    scale = 2.0 * max(float(jnp.max(jnp.abs(a))) for a in raw) / min(m.grid.spacing)
    assert_roundoff(div, scale=scale, n_ops=m.ops_per_step(), dtype=F64, label="wall_divergence")


@pytest.mark.parametrize("order", [2, 4])
def test_implicit_symmetry_flag(order):
    """Order-2 no-slip closure: <w, L_0 u>_W = <u, L_0 w>_W (ghost -u_0); order 4 is not symmetric (section 3)."""
    m = _wall_model(order=order)
    params = {"nu": 1.0}
    u = m.bc.apply_normal(_random(m, 14), m.grid, 0.0, params)
    w = m.bc.apply_normal(_random(m, 15), m.grid, 0.0, params)
    a = float(m.projection.inner(w, _lin(m, u, params)))
    b = float(m.projection.inner(u, _lin(m, w, params)))
    scale = float(m.projection.inner_abs(w, _lin(m, u, params)))
    assert m.implicit_is_symmetric() == (order == 2)
    if order == 2:
        assert_roundoff(abs(a - b), scale=scale, n_ops=2 * 12 * 11 * 2, dtype=F64, label="L0_symmetric")
    else:
        assert abs(a - b) > 1e-3 * scale


@eqx.filter_jit
def _tg_errors(m, u, p_exact, nu):
    """Return the Taylor-Green tendency error ``max |r + 2 nu u|`` and pressure error ``max |p - p_exact|``."""
    r = m.explicit_rhs(u, 0.0, {"nu": nu})
    err = jnp.maximum(*(jnp.max(jnp.abs(r[d] + 2 * nu * u[d])) for d in range(2)))
    return err, jnp.max(jnp.abs(m.pressure(u, 0.0, {"nu": nu}) - p_exact))


@pytest.mark.parametrize("form", FORMS)
def test_taylor_green_tendency_and_pressure_design_order_2(form):
    """Taylor-Green at t = 0: du/dt = -2 nu u and p = (cos 2x + cos 2y)/4 are reproduced at O(h^2)."""
    nu = 0.1
    hs, errs, perrs = [], [], []
    for n in (16, 32, 64, 128):
        m = make_mac(shape=(n, n), form=form)
        u = on_faces(taylor_green, m.grid, 0.0, {"nu": nu})
        c = m.grid.coordinates("cell")
        p_exact = 0.25 * (jnp.cos(2 * c[..., 0]) + jnp.cos(2 * c[..., 1]))
        err, perr = _tg_errors(m, u, p_exact, nu)
        errs.append(float(err))
        perrs.append(float(perr))
        hs.append(m.grid.spacing[0])
    n_ops = 4 * m.ops_per_step()
    # reference_abs: the largest single term of the tendency, |u . grad u| and |grad p| <= 1 (and |p| <= 1/2)
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0, label=f"tg_{form}", n_ops_hint=n_ops)
    assert_convergence_order(hs, perrs, expected=2.0, reference_abs=0.5, label=f"p_{form}", n_ops_hint=n_ops)


def test_conserved_totals_and_galilean_lengths_hand_values():
    """sum_W of the constant field (1, 2) on [0, 2 pi] x [0, 3] is (6 pi, 12 pi); lengths are the periods."""
    m = make_mac(shape=(8, 6), upper=(TWO_PI, 3.0))
    one = tuple(jnp.ones(m.grid.measure(f).shape) for f in ("face0", "face1"))
    tot = m.conserved_totals(m.boost(tuple(0 * a for a in one), (1.0, 2.0)))
    assert tot.shape == (2,)
    assert_array_roundoff(tot, jnp.array([6 * math.pi, 12 * math.pi]), n_ops=48, dtype=F64, label="totals")
    assert m.galilean_lengths() == (TWO_PI, 3.0)
    w = _wall_model()
    assert w.galilean_lengths() == (None, None)
    assert w.conserved_totals(_random(w, 1)).shape == (0,)


def test_kinetic_energy_hand_value():
    """E = <u, u>_W / 2 of the uniform field (1, 2) on [0, 2 pi]^2 is (1 + 4) (2 pi)^2 / 2."""
    m = make_mac(shape=(8, 8))
    zero = tuple(jnp.zeros(m.grid.measure(f).shape) for f in ("face0", "face1"))
    e = float(m.kinetic_energy(m.boost(zero, (1.0, 2.0))))
    assert_roundoff(abs(e - 2.5 * TWO_PI**2), scale=2.5 * TWO_PI**2, n_ops=128, dtype=F64, label="energy")


def test_max_stable_dt_hand_value():
    """min(advective CFL 1 bound h / (|U| + |V|), diffusive bound h^2 / (4 nu)) for a uniform field."""
    m = make_mac(shape=(16, 16))
    h = m.grid.spacing[0]
    zero = tuple(jnp.zeros(m.grid.measure(f).shape) for f in ("face0", "face1"))
    s = m.boost(zero, (1.0, -0.5))
    assert_roundoff(abs(float(m.max_stable_dt(s, {"nu": 0.01})) - h / 1.5), scale=h, n_ops=8, dtype=F64, label="dt_a")
    dt_d = float(m.max_stable_dt(s, {"nu": 10.0}))
    assert_roundoff(abs(dt_d - h**2 / 40.0), scale=h**2, n_ops=8, dtype=F64, label="dt_d")


def test_ops_per_step_and_implicit_rhs():
    """ops_per_step = 4 (40 + 4 ceil(log2 N_cells) + 8) = 352 on 32 x 32; implicit_rhs is zero."""
    m = make_mac()
    assert m.ops_per_step() == 352
    u = _random(m, 2)
    z = m.implicit_rhs(u, 0.0, {"nu": 0.1})
    assert all(a.shape == b.shape and float(jnp.max(jnp.abs(a))) == 0.0 for a, b in zip(z, u, strict=True))
    assert m.velocity(u) is u
    assert m.with_velocity(z, u) is u


def _bad_config(rule):
    per = (Periodic(), Periodic())
    wall = (NoSlip((0.0, 0.0)), FreeSlip())
    g = StaggeredGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, True), halo=1)
    pb = poisson_problem_for(g)
    proj = MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))

    def build(grid=g, rules=(per, per), projection=proj):
        bc = StaggeredVelocityBC(rules=rules, order=2)
        return MACNavierStokes(grid=grid, bc=bc, projection=projection, forcing=(), form="skew")

    if rule == "grid_ndim":
        g3 = StaggeredGrid(shape=(4, 4, 4), lower=(0.0,) * 3, upper=(1.0,) * 3, periodic=(True,) * 3, halo=1)
        pb3 = poisson_problem_for(g3)
        proj3 = MACProjection(grid=g3, problem=pb3, solver=FFTPoissonSolver(pb3))
        return lambda: build(grid=g3, rules=(per, per, per), projection=proj3)
    if rule == "rule_count":
        return lambda: build(rules=(per,))
    if rule == "rule_periodicity":
        return lambda: build(rules=(per, wall))
    if rule == "projection_grid":
        g2 = StaggeredGrid(shape=(8, 4), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, True), halo=1)
        pb2 = poisson_problem_for(g2)
        return lambda: build(projection=MACProjection(grid=g2, problem=pb2, solver=FFTPoissonSolver(pb2)))
    m = build()
    zero = tuple(jnp.zeros(m.grid.measure(f).shape) for f in ("face0", "face1"))
    if rule == "boost_length":
        return lambda: m.boost(zero, (1.0,))
    w = _wall_model()
    wz = tuple(jnp.zeros(w.grid.measure(f).shape) for f in ("face0", "face1"))
    if rule == "boost_wall":
        return lambda: w.boost(wz, (1.0, 0.0))
    return lambda: w.energy_budget(wz, 0.0, {"nu": 0.1})


MATCH = {
    "grid_ndim": "2D only",
    "rule_count": "rule pairs",
    "rule_periodicity": "inconsistent with grid.periodic",
    "projection_grid": "projection.grid",
    "boost_length": "entries",
    "boost_wall": "wall axis",
    "energy_wall": "fully periodic",
}


@pytest.mark.parametrize("rule", list(MATCH))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules: 2D only, BC rules consistent with grid.periodic, wall budgets and boosts."""
    with pytest.raises(ValueError, match=MATCH[rule]):
        _bad_config(rule)()


def test_float32_preserved_and_jit_matches_eager():
    """Dtype contract: float32 velocity gives a float32 tendency; jit and eager agree to round-off."""
    m = make_mac(shape=(8, 8))
    u32 = _random(m, 5, jnp.float32)
    r32 = _rhs(m, u32, {"nu": 0.1})
    assert all(a.dtype == jnp.float32 for a in r32)
    assert m.kinetic_energy(u32).dtype == jnp.float32
    u = _random(m, 6)
    eager = m.explicit_rhs(u, 0.0, {"nu": 0.1})
    jitted = eqx.filter_jit(m.explicit_rhs)(u, 0.0, {"nu": 0.1})
    for a, b in zip(jitted, eager, strict=True):
        assert_array_roundoff(a, b, n_ops=m.ops_per_step(), dtype=F64, label="jit_eager")


def test_vmap_matches_loop():
    """Batching over states with jax.vmap equals the per-state loop (shape contract under vmap)."""
    m = make_mac(shape=(8, 6))
    states = [_random(m, 10 + k) for k in range(3)]
    batch = tuple(jnp.stack([st[c] for st in states]) for c in range(2))
    out = jax.vmap(lambda st: _rhs(m, st, {"nu": 0.1}))(batch)
    assert out[0].shape == (3, 8, 6)
    assert out[1].shape == (3, 8, 6)
    for k, st in enumerate(states):
        ref = _rhs(m, st, {"nu": 0.1})
        for c in range(2):
            assert_array_roundoff(out[c][k], ref[c], n_ops=m.ops_per_step(), dtype=F64, label="vmap")


def test_check_grads():
    """explicit_rhs is polynomial in u and nu followed by the linear projection: fwd and rev derivatives."""
    m = _wall_model(n=(6, 5))

    def rhs(st, nu):
        # check_grads perturbs with NumPy arrays; the jaxtyping hook requires jax.Array inputs
        return m.explicit_rhs(tuple(jnp.asarray(a) for a in st), 0.0, {"nu": nu})

    check_grads(jax.jit(rhs), (_random(m, 8), 0.1), order=1, modes=["fwd", "rev"])


def test_no_retracing():
    """Repeated jitted calls with the same shapes and dtypes trace once."""
    m = make_mac(shape=(8, 8))

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def rhs(st, nu):
        return m.explicit_rhs(st, 0.0, {"nu": nu})

    for k in range(3):
        rhs(_random(m, 20 + k), jnp.asarray(0.1 + 0.01 * k))


def test_registry_smoke_case():
    """Section 9 row: periodic 32 x 32 skew, FFT, RK4, nu = 0.05, dt = 0.0625, 8 steps, P(TG + modes) + (1, 0.5)."""
    case = MAC_ROW.smoke_case()
    m = case.model
    assert isinstance(m, MACNavierStokes)
    assert isinstance(case.stepper, RK4)
    assert m.grid.shape == (32, 32)
    assert m.form == "skew"
    assert m.grid.periodic == (True, True)
    assert isinstance(m.projection.solver, FFTPoissonSolver)
    assert (case.dt, case.n_steps, case.params["nu"]) == (0.0625, 8, 0.05)
    h = m.grid.spacing[0]
    umax = max(float(jnp.max(jnp.abs(a))) for a in case.state0)
    div = float(jnp.max(jnp.abs(m.projection.divergence(case.state0))))
    assert_roundoff(div, scale=4 * umax / h, n_ops=m.ops_per_step() // 4, dtype=F64, label="smoke_div")
    tot = m.conserved_totals(case.state0)
    assert_array_roundoff(tot, jnp.array([TWO_PI**2, 0.5 * TWO_PI**2]), n_ops=2048, dtype=F64, label="smoke_totals")
    assert float(case.objective(case.state0)) > 0.0
    assert MAC_ROW.metadata is MACNavierStokes.metadata
    assert MAC_ROW.metadata.invariants == frozenset({"conservation", "translation", "energy_budget", "galilean"})
    assert MAC_ROW.metadata.ad_modes == frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
    assert MAC_ROW.refine is not None
    assert [MAC_ROW.refine(k).n_steps for k in range(4)] == [38, 75, 149, 297]
