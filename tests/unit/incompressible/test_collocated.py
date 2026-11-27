"""Unit tests of cfdlab.incompressible.collocated (contract docs/design/phase-05.md sections 4.7 and 9).

Collocated finite volume with Rhie-Chow face interpolation (Rhie and Chow 1983, doi:10.2514/3.8284), the
relaxation-independent coefficient of Majumdar (1988), doi:10.1080/10407788808913607, and central
differencing (Ferziger and Peric 2002, doi:10.1007/978-3-642-56026-2): hand values of the face flux, the
central gradient, the momentum and pressure-correction operators, momentum conservation, design order 2 on
Taylor-Green (Taylor and Green 1937, doi:10.1098/rspa.1937.0036), the registry smoke case, and the D4
checklist (dtype, jit, vmap, check_grads, retracing, invalid configuration).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import GhostBC, NoSlip, Periodic
from cfdlab.grids.uniform import UniformGrid
from cfdlab.incompressible.collocated import (
    COLLOCATED_ROW,
    CollocatedNavierStokes,
    make_collocated,
    rhie_chow_flux,
)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

TWO_PI = 2.0 * math.pi
F64 = jnp.float64


def _model(nx=16, ny=16, ly=TWO_PI):
    return make_collocated(shape=(nx, ny), upper=(TWO_PI, ly))


def _xy(model, dtype=F64):
    c = model.grid.coordinates("cell").astype(dtype)
    return c[..., 0], c[..., 1]


def _random_state(model, seed, dtype=F64):
    keys = jax.random.split(jax.random.key(seed), 5)
    return tuple(jax.random.normal(k, model.grid.shape, dtype) for k in keys)


def _tg_state(model, dtype=F64):
    """Taylor-Green cell values and exact face-normal velocities (discretely solenoidal on square cells)."""
    x, y = _xy(model, dtype)
    hx, hy = model.grid.spacing
    u = jnp.sin(x) * jnp.cos(y)
    v = -jnp.cos(x) * jnp.sin(y)
    p = 0.25 * (jnp.cos(2 * x) + jnp.cos(2 * y))
    fe = jnp.sin(x + hx / 2) * jnp.cos(y)
    fn = -jnp.cos(x) * jnp.sin(y + hy / 2)
    return (u, v, p, fe, fn)


def test_central_gradient_hand_value():
    """Central difference of sin x + cos 2y is cos x sin(h)/h and -2 sin 2y sin(2h)/(2h) (Taylor series, exact)."""
    m = _model(16, 8)
    x, y = _xy(m)
    hx, hy = m.grid.spacing
    gx, gy = m.central_gradient(jnp.sin(x) + jnp.cos(2 * y))
    ex = jnp.cos(x) * math.sin(hx) / hx
    ey = -jnp.sin(2 * y) * math.sin(2 * hy) / hy
    assert_array_roundoff(gx, ex, n_ops=4, dtype=F64, label="central_gradient_x")
    assert_array_roundoff(gy, ey, n_ops=4, dtype=F64, label="central_gradient_y")


def test_rhie_chow_flux_smooth_pressure_hand_value():
    """Rhie-Chow correction on p = sin x: -d cos(x_f) [2 sin(h/2)/h - cos(h/2) sin(h)/h] (Rhie and Chow 1983)."""
    m = _model(16, 16)
    x, _ = _xy(m)
    h = m.grid.spacing[0]
    d = 0.3
    zero = jnp.zeros_like(x)
    fe, fn = rhie_chow_flux(zero, zero, jnp.sin(x), jnp.full_like(x, d), m.grid)
    factor = 2 * math.sin(h / 2) / h - math.cos(h / 2) * math.sin(h) / h
    expected = -d * jnp.cos(x + h / 2) * factor
    # scale: summed magnitudes of the face jump (2 |p| / h) and the averaged gradients (|g| <= 1), times d
    assert_roundoff(
        float(jnp.max(jnp.abs(fe - expected))), scale=d * (2 / h + 1), n_ops=12, dtype=F64, label="rc_smooth_east"
    )
    assert_roundoff(float(jnp.max(jnp.abs(fn))), scale=d, n_ops=12, dtype=F64, label="rc_smooth_north")


def test_rhie_chow_flux_sees_checkerboard():
    """A checkerboard has zero central gradient but face jump -2(-1)^(i+j): F = bar(u) + 2 d (-1)^(i+j) / h."""
    m = _model(8, 6, ly=3.0)
    hx, hy = m.grid.spacing
    i, j = np.meshgrid(np.arange(8), np.arange(6), indexing="ij")
    cb = jnp.asarray((-1.0) ** (i + j))
    u, v = jnp.full((8, 6), 0.7), jnp.full((8, 6), -0.2)
    gx, gy = m.central_gradient(cb)
    assert float(jnp.max(jnp.abs(gx)) + jnp.max(jnp.abs(gy))) == 0.0
    d = jnp.full((8, 6), 0.5)
    fe, fn = rhie_chow_flux(u, v, cb, d, m.grid)
    assert_array_roundoff(fe, 0.7 + 2 * 0.5 * cb / hx, n_ops=12, dtype=F64, label="rc_checkerboard_east")
    assert_array_roundoff(fn, -0.2 + 2 * 0.5 * cb / hy, n_ops=12, dtype=F64, label="rc_checkerboard_north")


def test_rhie_chow_flux_constant_fields():
    """Constant velocity and pressure: the face flux is the velocity itself (consistency of the interpolation)."""
    m = _model(8, 8)
    one = jnp.ones((8, 8))
    fe, fn = rhie_chow_flux(1.5 * one, -0.5 * one, 3.0 * one, 0.2 * one, m.grid)
    assert_array_roundoff(fe, 1.5 * one, n_ops=12, dtype=F64, label="rc_const_east")
    assert_array_roundoff(fn, -0.5 * one, n_ops=12, dtype=F64, label="rc_const_north")


def test_momentum_operator_hand_value():
    """A(F) phi on constant F and phi = sin x: U cos x sin(h)/h + nu sin x (2 - 2 cos h)/h^2 (central FV)."""
    m = _model(16, 16)
    x, _ = _xy(m)
    h = m.grid.spacing[0]
    nu, uu, vv = 0.1, 0.8, -0.3
    flux = (jnp.full(m.grid.shape, uu), jnp.full(m.grid.shape, vv))
    op, a_p = m.momentum_operator(flux, {"nu": nu})
    got = op.mv(jnp.sin(x))
    expected = uu * jnp.cos(x) * math.sin(h) / h + nu * jnp.sin(x) * (2 - 2 * math.cos(h)) / h**2
    scale = 2 * (abs(uu) + abs(vv)) / h + 8 * nu / h**2
    assert_roundoff(float(jnp.max(jnp.abs(got - expected))), scale=scale, n_ops=16, dtype=F64, label="A_hand")
    assert_array_roundoff(a_p, jnp.full(m.grid.shape, 4 * nu / h**2), n_ops=8, dtype=F64, label="aP_const")


def test_momentum_operator_diagonal_is_a_p():
    """a_P is the diagonal of the materialized A(F) for an arbitrary (non-solenoidal) flux."""
    m = _model(6, 5, ly=2.0)
    s = _random_state(m, 4)
    op, a_p = m.momentum_operator((s[3], s[4]), {"nu": 0.05})
    diag = jnp.diag(op.as_matrix()).reshape(m.grid.shape)
    assert_array_roundoff(diag, a_p, n_ops=8, dtype=F64, label="aP_diag")
    assert op.in_structure().shape == m.grid.shape


def test_pressure_correction_operator_hand_value_and_null_space():
    """sum_f d_f (p_N - p_P)/h_f^2: d = 1 gives the 5-point Laplacian; symmetric NSD with constants in the kernel."""
    m = _model(8, 8)
    x, _ = _xy(m)
    h = m.grid.spacing[0]
    one = jnp.ones(m.grid.shape)
    lap = m.pressure_correction_operator((one, one)).mv(jnp.sin(x))
    expected = -(2 - 2 * math.cos(h)) / h**2 * jnp.sin(x)
    assert_roundoff(float(jnp.max(jnp.abs(lap - expected))), scale=8 / h**2, n_ops=8, dtype=F64, label="M_lap")
    keys = jax.random.split(jax.random.key(7), 2)
    d = tuple(0.5 + jax.random.uniform(k, m.grid.shape, F64) for k in keys)
    op = m.pressure_correction_operator(d)
    mat = np.asarray(op.as_matrix())
    big = float(np.max(np.abs(mat)))
    n = mat.shape[0]
    assert_roundoff(float(np.max(np.abs(mat - mat.T))), scale=big, n_ops=4, dtype=F64, label="M_symmetric")
    assert_roundoff(float(np.max(np.abs(mat @ np.ones(n)))), scale=4 * big, n_ops=8, dtype=F64, label="M_constants")
    lam = np.linalg.eigvalsh(mat)
    lam_max = float(np.max(np.abs(lam)))
    assert_roundoff(max(float(lam[-1]), 0.0), scale=lam_max, n_ops=n, dtype=F64, label="M_nsd")
    assert float(lam[-2]) < -0.01 * lam_max  # the kernel is one-dimensional (constants only)
    assert lx_tags(op) >= {"symmetric", "negative_semidefinite"}


def lx_tags(op):
    """Names of the lineax structure tags of ``op`` that this module checks."""
    names = {lx.symmetric_tag: "symmetric", lx.negative_semidefinite_tag: "negative_semidefinite"}
    return {names[t] for t in op.tags if t in names}


def _abs_terms(m, s, nu):
    """Return the summed magnitudes of every term of the momentum tendency (round-off scale), per cell."""
    hx, hy = m.grid.spacing
    u, v, p, fe, fn = (np.asarray(a) for a in s)

    def r(a, k, ax):
        return np.roll(a, k, axis=ax)

    out = []
    for phi in (u, v):
        conv = (
            np.abs(fe) * (np.abs(phi) + np.abs(r(phi, -1, 0)))
            + np.abs(r(fe, 1, 0)) * (np.abs(phi) + np.abs(r(phi, 1, 0)))
        ) / (2 * hx)
        conv += (
            np.abs(fn) * (np.abs(phi) + np.abs(r(phi, -1, 1)))
            + np.abs(r(fn, 1, 1)) * (np.abs(phi) + np.abs(r(phi, 1, 1)))
        ) / (2 * hy)
        diff = nu * (
            (np.abs(r(phi, -1, 0)) + 2 * np.abs(phi) + np.abs(r(phi, 1, 0))) / hx**2
            + (np.abs(r(phi, -1, 1)) + 2 * np.abs(phi) + np.abs(r(phi, 1, 1))) / hy**2
        )
        grad = (np.abs(r(p, -1, 0)) + np.abs(r(p, 1, 0))) / (2 * hx) + (np.abs(r(p, -1, 1)) + np.abs(r(p, 1, 1))) / (
            2 * hy
        )
        out.append(conv + diff + grad)
    return out


def test_explicit_rhs_slots_and_momentum_conservation():
    """Pressure and flux slots have zero tendency; the conservative central form conserves sum_P u V exactly."""
    m = _model(12, 10, ly=3.0)
    s = _random_state(m, 1)
    params = {"nu": 0.07}
    ds = m.explicit_rhs(s, 0.0, params)
    for k in (2, 3, 4):
        assert float(jnp.max(jnp.abs(ds[k]))) == 0.0
    vol = math.prod(m.grid.spacing)
    totals = np.asarray(m.conserved_totals(ds))
    scales = [vol * float(np.sum(a)) for a in _abs_terms(m, s, params["nu"])]
    for c in range(2):
        assert_roundoff(abs(totals[c]), scale=scales[c], n_ops=12 * 10 + 20, dtype=F64, label=f"momentum_{c}")
    assert np.max(np.abs(np.asarray(ds[0]))) > 0.1


def test_implicit_rhs_is_zero():
    """The model is fully explicit: implicit_rhs returns zeros of the state structure."""
    m = _model(8, 8)
    s = _random_state(m, 2)
    z = m.implicit_rhs(s, 0.0, {"nu": 0.1})
    assert len(z) == 5
    assert all(a.shape == m.grid.shape and float(jnp.max(jnp.abs(a))) == 0.0 for a in z)


def test_taylor_green_tendency_design_order_2():
    """Truncation error of the semi-discrete tendency on Taylor-Green (du/dt = -2 nu u at t = 0) is O(h^2)."""
    nu = 0.1
    hs, errs = [], []
    for n in (16, 32, 64, 128):
        m = _model(n, n)
        s = _tg_state(m)
        ds = m.explicit_rhs(s, 0.0, {"nu": nu})
        err = max(float(jnp.max(jnp.abs(ds[c] + 2 * nu * s[c]))) for c in (0, 1))
        hs.append(m.grid.spacing[0])
        errs.append(err)
    # reference_abs: the largest single term of the tendency, |u . grad u| and |grad p| <= 1
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0, label="collocated_tg_tendency", n_ops_hint=40)


def test_conserved_totals_hand_value():
    """sum_P (u, v) V of the constant field (1, 2) on [0, 2 pi] x [0, 3] is (6 pi, 12 pi)."""
    m = _model(8, 6, ly=3.0)
    one = jnp.ones(m.grid.shape)
    s = (one, 2 * one, one, one, one)
    tot = m.conserved_totals(s)
    assert tot.shape == (2,)
    assert_array_roundoff(tot, jnp.array([6 * math.pi, 12 * math.pi]), n_ops=48, dtype=F64, label="totals")


def test_max_stable_dt_hand_value():
    """min(advective CFL 1 bound h / (|U| + |V|), diffusive bound h^2 / (4 nu)) on the stored face fluxes."""
    m = _model(16, 16)
    h = m.grid.spacing[0]
    one = jnp.ones(m.grid.shape)
    s = (0 * one, 0 * one, 0 * one, 1.0 * one, -0.5 * one)
    dt_adv = float(m.max_stable_dt(s, {"nu": 0.1}))
    assert_roundoff(abs(dt_adv - h / 1.5), scale=h, n_ops=8, dtype=F64, label="dt_advective")
    dt_diff = float(m.max_stable_dt(s, {"nu": 10.0}))
    assert_roundoff(abs(dt_diff - h**2 / 40.0), scale=h**2, n_ops=8, dtype=F64, label="dt_diffusive")


def _bad_config(rule):
    per = (Periodic(), Periodic())
    if rule == "grid_ndim":
        g = UniformGrid(shape=(8,), lower=(0.0,), upper=(1.0,), halo=1)
        return lambda: CollocatedNavierStokes(grid=g, bc=GhostBC(rules=(per,), order=2))
    g = UniformGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    if rule == "rule_count":
        return lambda: CollocatedNavierStokes(grid=g, bc=GhostBC(rules=(per, per, per), order=2))
    if rule == "wall_rule":
        wall = (NoSlip((0.0, 0.0)), NoSlip((0.0, 0.0)))
        return lambda: CollocatedNavierStokes(grid=g, bc=GhostBC(rules=(per, wall), order=2))
    if rule == "rhie_chow_ndim":
        g3 = UniformGrid(shape=(8, 8, 2), lower=(0.0,) * 3, upper=(1.0,) * 3, halo=1)
        z = jnp.zeros((8, 8))
        return lambda: rhie_chow_flux(z, z, z, z, g3)
    z = jnp.zeros((8, 7))
    return lambda: rhie_chow_flux(z, z, z, z, g)


MATCH = {
    "grid_ndim": "2D only",
    "rule_count": "rule pairs",
    "wall_rule": "Periodic rules only",
    "rhie_chow_ndim": "2D only",
    "rhie_chow_shape": "must have shape",
}


@pytest.mark.parametrize("rule", list(MATCH))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules: 2D only, one periodic rule pair per axis (Q5), arrays on grid.shape."""
    with pytest.raises(ValueError, match=MATCH[rule]):
        _bad_config(rule)()


def test_float32_preserved_and_jit_matches_eager():
    """Dtype contract: float32 states give float32 tendencies and fluxes; jit and eager agree to round-off."""
    m = _model(8, 8)
    s32 = _random_state(m, 5, jnp.float32)
    ds32 = m.explicit_rhs(s32, 0.0, {"nu": 0.1})
    assert all(a.dtype == jnp.float32 for a in ds32)
    fl = rhie_chow_flux(s32[0], s32[1], s32[2], jnp.abs(s32[3]), m.grid)
    assert all(a.dtype == jnp.float32 for a in fl)
    assert all(a.dtype == jnp.float32 for a in m.central_gradient(s32[2]))
    s = _random_state(m, 6)
    eager = m.explicit_rhs(s, 0.0, {"nu": 0.1})
    jitted = eqx.filter_jit(m.explicit_rhs)(s, 0.0, {"nu": 0.1})
    for a, b in zip(jitted, eager, strict=True):
        assert_array_roundoff(a, b, n_ops=40, dtype=F64, label="jit_eager")


def test_vmap_matches_loop():
    """Batching over states with jax.vmap equals the per-state loop (shape contract under vmap)."""
    m = _model(8, 6, ly=3.0)
    states = [_random_state(m, 10 + k) for k in range(3)]
    batch = tuple(jnp.stack([st[c] for st in states]) for c in range(5))
    out = jax.vmap(lambda st: m.explicit_rhs(st, 0.0, {"nu": 0.1}))(batch)
    assert all(a.shape == (3, 8, 6) for a in out)
    for k, st in enumerate(states):
        ref = m.explicit_rhs(st, 0.0, {"nu": 0.1})
        for c in range(5):
            assert_array_roundoff(out[c][k], ref[c], n_ops=40, dtype=F64, label="vmap")
    fl = jax.vmap(lambda st: rhie_chow_flux(st[0], st[1], st[2], 1.0 + st[3] ** 2, m.grid))(batch)
    assert fl[0].shape == (3, 8, 6)


def test_check_grads():
    """explicit_rhs (state and nu) and rhie_chow_flux are polynomial in their inputs: fwd and rev derivatives."""
    m = _model(6, 6)
    s = _random_state(m, 8)

    def rhs(st, nu):
        # check_grads perturbs with NumPy arrays; the jaxtyping hook requires jax.Array inputs
        return m.explicit_rhs(tuple(jnp.asarray(a) for a in st), 0.0, {"nu": nu})

    check_grads(rhs, (s, 0.1), order=1, modes=["fwd", "rev"])
    check_grads(
        lambda u, v, p, d: rhie_chow_flux(*(jnp.asarray(a) for a in (u, v, p, d)), m.grid),
        (*s[:3], 1.0 + s[3] ** 2),
        order=1,
        modes=["fwd", "rev"],
    )


def test_no_retracing():
    """Repeated jitted calls with the same shapes and dtypes trace once."""
    m = _model(8, 8)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def rhs(st, nu):
        return m.explicit_rhs(st, 0.0, {"nu": nu})

    for k in range(3):
        rhs(_random_state(m, 20 + k), jnp.asarray(0.1 + 0.01 * k))


def test_registry_smoke_case():
    """Section 9 row: periodic 16 x 16 Taylor-Green, RK4, nu = 0.1, dt = h/16, 8 steps, solenoidal face fluxes."""
    from cfdlab.time.explicit import RK4

    case = COLLOCATED_ROW.smoke_case()
    m = case.model
    assert isinstance(m, CollocatedNavierStokes)
    assert isinstance(case.stepper, RK4)
    assert m.grid.shape == (16, 16)
    h = m.grid.spacing[0]
    assert case.n_steps == 8
    assert_roundoff(abs(case.dt - h / 16), scale=h, n_ops=2, dtype=F64, label="smoke_dt")
    assert case.params["nu"] == 0.1
    fe, fn = (np.asarray(a) for a in case.state0[3:])
    div = (fe - np.roll(fe, 1, axis=0)) / h + (fn - np.roll(fn, 1, axis=1)) / h
    assert_roundoff(float(np.max(np.abs(div))), scale=4 / h, n_ops=4, dtype=F64, label="smoke_div")
    ref = _tg_state(m)
    for a, b in zip(case.state0, ref, strict=True):
        assert_array_roundoff(a, b, n_ops=8, dtype=F64, label="smoke_state0")
    assert float(case.objective(case.state0)) > 0.0
    assert COLLOCATED_ROW.metadata is CollocatedNavierStokes.metadata
    assert COLLOCATED_ROW.metadata.invariants == frozenset({"translation"})
    assert COLLOCATED_ROW.metadata.ad_modes == frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
