"""Unit tests of cfdlab.incompressible.fractional_step (contract docs/design/phase-05.md sections 4.5, 8 and 10).

Chorin projection (Chorin 1968, doi:10.1090/S0025-5718-1968-0242392-2; Temam 1969, doi:10.1007/BF00247696) and
incremental pressure correction (van Kan 1986, doi:10.1137/0907059; rotational form of Guermond, Minev and Shen
2006, doi:10.1016/j.cma.2005.10.010) on the periodic MAC model: hand values on a viscous shear mode (backward
Euler and BDF2 amplification factors), the BDF1 start of IPC equal to the Chorin step, the rotational pressure
update, discrete solenoidality after each step, the declared time orders (1 and 2) by Richardson differences, the
Taylor-Green error (Taylor and Green 1937, doi:10.1098/rspa.1937.0036) at design order 2 with ``dt = h/2``, the
symmetric tag rule for the implicit operator, and the D4 checklist (dtype, jit, vmap, check_grads, retracing,
invalid configuration).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import Periodic
from cfdlab.bc.staggered import StaggeredVelocityBC
from cfdlab.core.interfaces import Case
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.fractional_step import ChorinProjection, IncrementalPressureCorrection, IPCState
from cfdlab.incompressible.mac_model import MAC_ROW, MACNavierStokes, make_mac
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.krylov import CG, GMRES
from cfdlab.testing import fixtures as F
from cfdlab.testing.invariants import CATALOG, run_case
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff
from cfdlab.verification.exact.incompressible import on_faces, taylor_green

pytestmark = pytest.mark.unit

F64 = jnp.float64
NU = 0.1
PARAMS = {"nu": NU}
CG_RTOL = 1.0e-13  # solver configuration (Phase 02 amendment 22), not an assertion tolerance
CG_ATOL = 1.0e-13  # amendment 13: lineax tests componentwise in |b|; zero absolute tolerance may never converge
CG_MAX_STEPS = 2000
F32_RTOL = 1.0e-5  # float32 solves: relative accuracy above the float32 unit round-off
F32_ATOL = 1.0e-6


def _cg():
    return CG(rtol=CG_RTOL, atol=CG_ATOL, max_steps=CG_MAX_STEPS)


def _chorin(solver=None):
    return ChorinProjection(implicit_solver=_cg() if solver is None else solver)


def _ipc(rotational=False, solver=None):
    return IncrementalPressureCorrection(implicit_solver=_cg() if solver is None else solver, rotational=rotational)


STEPPERS = {"chorin": _chorin, "ipc": _ipc, "ipc_rotational": lambda: _ipc(rotational=True)}


def _tg(n=16, dtype=F64):
    """Model on [0, 2 pi]^2 and the Taylor-Green velocity plus 0.1 sin 2y in u at t = 0 (solenoidal)."""
    m = make_mac(shape=(n, n))
    u, v = on_faces(taylor_green, m.grid, 0.0, PARAMS)
    y = m.grid.coordinates("face0")[..., 1]
    return m, ((u + 0.1 * jnp.sin(2.0 * y)).astype(dtype), v.astype(dtype))


def _shear(n=8, amp=0.7):
    """Viscous shear mode u = amp sin y, v = 0: discrete convection vanishes and L_0 u = lambda u exactly."""
    m = make_mac(shape=(n, n))
    y = m.grid.coordinates("face0")[..., 1]
    s = (amp * jnp.sin(y), jnp.zeros(m.grid.coordinates("face1").shape[:-1]))
    h = m.grid.spacing[1]
    mu = 4.0 * math.sin(h / 2.0) ** 2 / h**2  # -lambda of the three-point Laplacian on sin y
    return m, s, mu


def _maxabs(t):
    return max(float(jnp.max(jnp.abs(x))) for x in jax.tree.leaves(t))


def _maxdiff(a, b):
    return max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def _n_solve(g):
    """Dependent chain of one transform-based solve, ``4 ceil(log2 N_cells) + 8`` (contract 2.2)."""
    return 4 * math.ceil(math.log2(math.prod(g.shape))) + 8


def _div_scale(g, u):
    """``max_i sum_d (|u_{d,i+1}| + |u_{d,i}|) / h_d`` on a periodic grid: summed term magnitudes of D u."""
    total = jnp.zeros(g.shape)
    for d, ud in enumerate(u):
        a = jnp.abs(ud)
        total = total + (jnp.roll(a, -1, axis=d) + a) / g.spacing[d]
    return float(jnp.max(total))


def test_declared_orders():
    """Contract section 4.5: Chorin is first order, IPC (BDF2 with extrapolated E) second order in time."""
    assert ChorinProjection.order == 1
    assert IncrementalPressureCorrection.order == 2


def test_chorin_shear_mode_hand_value():
    """Backward Euler on the viscous shear mode: u^{n+1} = u^n / (1 + dt nu mu), mu = 4 sin^2(h/2) / h^2.

    The discrete convection of a parallel shear flow vanishes and sin y is an eigenvector of the three-point
    Laplacian, so one Chorin step multiplies the mode by the backward Euler factor; v stays zero.
    """
    m, s, mu = _shear()
    dt = 0.3
    ch = _chorin()
    s1, ss1 = ch.step(m, s, ch.init(m, s, 0.0, dt, PARAMS), 0.0, dt, PARAMS)
    assert ss1 is None
    g = 1.0 / (1.0 + dt * NU * mu)
    # n_ops: one CG solve (exact in one iteration on an eigenvector) plus one FFT projection
    assert_array_roundoff(s1[0], g * s[0], n_ops=8 + _n_solve(m.grid), dtype=F64, label="chorin_shear_u")
    assert_roundoff(_maxabs(s1[1]), scale=_maxabs(s[0]), n_ops=_n_solve(m.grid), dtype=F64, label="chorin_shear_v")


def test_ipc_shear_mode_bdf1_then_bdf2():
    """IPC on the shear mode: the first step is BDF1, the second BDF2 with history (2 u^1 - u^0 / 2) / dt.

    u^1 = g1 u^0 with g1 = 1 / (1 + dt nu mu); u^2 = (2 g1 - 1/2) / (3/2 + dt nu mu) u^0 (phi stays zero to
    round-off because D u* = 0).
    """
    m, s, mu = _shear()
    dt = 0.3
    ipc = _ipc()
    ss0 = ipc.init(m, s, 0.0, dt, PARAMS)
    assert isinstance(ss0, IPCState)
    assert not bool(ss0.started)
    s1, ss1 = ipc.step(m, s, ss0, 0.0, dt, PARAMS)
    assert bool(ss1.started)
    assert _maxdiff(ss1.u_prev, s) == 0.0
    s2, _ = ipc.step(m, s1, ss1, dt, dt, PARAMS)
    g1 = 1.0 / (1.0 + dt * NU * mu)
    g2 = (2.0 * g1 - 0.5) / (1.5 + dt * NU * mu)
    n_ops = 2 * (8 + _n_solve(m.grid))
    assert_array_roundoff(s1[0], g1 * s[0], n_ops=n_ops, dtype=F64, label="ipc_shear_u1")
    assert_array_roundoff(s2[0], g2 * s[0], n_ops=n_ops, dtype=F64, label="ipc_shear_u2")
    assert_roundoff(_maxabs(s2[1]), scale=_maxabs(s[0]), n_ops=n_ops, dtype=F64, label="ipc_shear_v")


def test_ipc_first_step_is_bdf1():
    """The IPC start (BDF1, E^n alone, phi^0 = 0) is exactly the Chorin step: (I/dt - L_0) u* = u/dt + E + b.

    The pressure after the first step is psi = phi_p / dt with phi_p the projection potential of u*.
    """
    m, s = _tg(16)
    dt = 0.2
    ipc, ch = _ipc(), _chorin()
    s_ipc, ss1 = ipc.step(m, s, ipc.init(m, s, 0.0, dt, PARAMS), 0.0, dt, PARAMS)
    s_ch, _ = ch.step(m, s, ch.init(m, s, 0.0, dt, PARAMS), 0.0, dt, PARAMS)
    for a, b in zip(s_ipc, s_ch, strict=True):
        assert_array_roundoff(a, b, n_ops=2 * (8 + _n_solve(m.grid)), dtype=F64, label="ipc_start_is_chorin")
    e0 = m.explicit_part(s, 0.0, PARAMS)
    assert _maxdiff(ss1.explicit_prev, e0) == 0.0


def test_rotational_pressure_update():
    """Rotational form (Timmermans; Guermond, Minev and Shen 2006): phi^{n+1} = phi^n + psi - nu D u*.

    After the first step u* - u^1 = G phi_p and D u^1 = 0, so phi_rot - phi_std = -nu D u* = -nu dt D G phi_std
    (a0 = 1, psi = phi_p / dt); the velocities are identical.
    """
    m, s = _tg(16)
    dt = 0.2
    std, rot = _ipc(), _ipc(rotational=True)
    v_std, ss_std = std.step(m, s, std.init(m, s, 0.0, dt, PARAMS), 0.0, dt, PARAMS)
    v_rot, ss_rot = rot.step(m, s, rot.init(m, s, 0.0, dt, PARAMS), 0.0, dt, PARAMS)
    assert_array_roundoff(v_rot[0], v_std[0], n_ops=8 + _n_solve(m.grid), dtype=F64, label="rot_velocity")
    want = -NU * dt * m.projection.divergence(m.projection.gradient(ss_std.phi))
    got = ss_rot.phi - ss_std.phi
    scale = NU * _div_scale(m.grid, m.projection.gradient(ss_std.phi)) * dt + _maxabs(want)
    assert_roundoff(_maxdiff(got, want), scale=scale, n_ops=2 * _n_solve(m.grid), dtype=F64, label="rot_phi")


@pytest.mark.parametrize("name", list(STEPPERS))
def test_step_is_discretely_solenoidal(name):
    """Projection step: D u^{n+1} = 0 to the FFT round-off after every step (Chorin 1968)."""
    m, s = _tg(16)
    st = STEPPERS[name]()
    dt = 0.1
    ss = st.init(m, s, 0.0, dt, PARAMS)
    for k in range(3):
        s, ss = st.step(m, s, ss, k * dt, dt, PARAMS)
        div = _maxabs(m.projection.divergence(s))
        assert_roundoff(div, scale=_div_scale(m.grid, s), n_ops=_n_solve(m.grid), dtype=F64, label=f"div_{name}")


@pytest.mark.parametrize("name", ["chorin", "ipc"])
def test_declared_time_order(name):
    """Richardson differences at fixed n = 16 shrink as dt^q, q = the declared order (1 Chorin, 2 IPC).

    Chorin: forward Euler on E and backward Euler on nu L_0 (projection splitting, first order). IPC: BDF2 with
    second-order extrapolation of E (van Kan 1986). Checked by CATALOG["dt_independence"] (dt = 0.05 / 2^j).
    """
    m, s = _tg(16)
    case = Case(m, STEPPERS[name](), s, PARAMS, 0.05, 8, lambda u: sum(jnp.sum(x**2) for x in u))
    CATALOG["dt_independence"](MAC_ROW, case)


@pytest.mark.parametrize("rotational", [False, True], ids=["standard", "rotational"])
def test_ipc_taylor_green_order2(rotational):
    """Taylor-Green with IPC at dt = T / ceil(T / (h/2)), T = 1, nu = 0.1: combined error O(h^2) (design order 2).

    Contract section 10 (P05-C02 prototype, standard and rotational identical): 2.666e-3, 7.084e-4, 1.823e-4 at
    n = 16, 32, 64; the JAX build must reproduce them within a factor 2.
    """
    errs, hs = [], []
    for n in (16, 32, 64):
        m = make_mac(shape=(n, n))
        h = m.grid.spacing[0]
        n_steps = math.ceil(1.0 / (0.5 * h))
        s0 = on_faces(taylor_green, m.grid, 0.0, PARAMS)
        case = Case(m, _ipc(rotational), s0, PARAMS, 1.0 / n_steps, n_steps, lambda u: jnp.sum(u[0] ** 2))
        errs.append(_maxdiff(run_case(case), on_faces(taylor_green, m.grid, 1.0, PARAMS)))
        hs.append(h)
    assert_convergence_order(
        hs, errs, expected=2.0, reference_abs=1.0, label="ipc_taylor_green", n_ops_hint=128 * 64 * 64
    )


def _order4_model():
    """Periodic MAC model with the order-4 closure: implicit_is_symmetric() is False."""
    g = StaggeredGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(2 * math.pi, 2 * math.pi), periodic=(True, True), halo=2)
    bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (Periodic(), Periodic())), order=4)
    pb = poisson_problem_for(g)
    proj = MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))
    return MACNavierStokes(grid=g, bc=bc, projection=proj, forcing=(), form="skew")


def test_symmetric_tag_follows_model():
    """The implicit operator is tagged symmetric positive (semi)definite iff model.implicit_is_symmetric().

    An untagged operator is rejected by CG (ValueError) and accepted by GMRES; the GMRES step matches backward
    Euler on the shear mode (the periodic viscous operator is the three-point Laplacian for either closure
    order, eigenvalue -4 sin^2(h/2) / h^2; the tag follows the declared closure order, not the stencil).
    """
    m = _order4_model()
    assert not m.implicit_is_symmetric()
    assert _tg(8)[0].implicit_is_symmetric()
    y = m.grid.coordinates("face0")[..., 1]
    s = (0.7 * jnp.sin(y), jnp.zeros(m.grid.coordinates("face1").shape[:-1]))
    ch = _chorin()
    with pytest.raises(ValueError, match="CG requires"):
        ch.step(m, s, None, 0.0, 0.3, PARAMS)
    gm = _chorin(GMRES(rtol=CG_RTOL, atol=CG_ATOL, max_steps=200))
    s1, _ = gm.step(m, s, None, 0.0, 0.3, PARAMS)
    h = m.grid.spacing[1]
    mu = 4.0 * math.sin(h / 2.0) ** 2 / h**2
    assert_array_roundoff(s1[0], s[0] / (1 + 0.3 * NU * mu), n_ops=64 + _n_solve(m.grid), dtype=F64, label="o4")


def _bad_init(name):
    def go():
        st = STEPPERS[name]()
        u0 = jnp.linspace(0.5, 1.5, 4)
        st.init(F.LinearDecay(), u0, 0.0, 0.1, {"k": 1.0})

    return go


def _bad_step(name):
    def go():
        m, s = _tg(8)
        st = STEPPERS[name]()
        ss = st.init(m, s, 0.0, 0.1, PARAMS)
        st.step(F.LinearDecay(), jnp.linspace(0.5, 1.5, 4), ss, 0.0, 0.1, {"k": 1.0})

    return go


BAD = {
    "chorin_init_model": _bad_init("chorin"),
    "ipc_init_model": _bad_init("ipc"),
    "chorin_step_model": _bad_step("chorin"),
    "ipc_step_model": _bad_step("ipc"),
}


@pytest.mark.parametrize("rule", list(BAD))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rule: init (and step) require an AbstractProjectionModel."""
    with pytest.raises(ValueError, match="AbstractProjectionModel"):
        BAD[rule]()


def test_chorin_requires_projection_model():
    """Contract section 10 highlight: Chorin on a non-projection model (linear decay) raises ValueError."""
    with pytest.raises(ValueError, match=r"AbstractProjectionModel.*LinearDecay"):
        _bad_init("chorin")()


@pytest.mark.parametrize("name", list(STEPPERS))
def test_float32_preserved_and_jit_matches_eager(name):
    """Dtype contract: float32 states and stepper state stay float32; jit and eager steps agree to round-off."""
    m, s32 = _tg(8, jnp.float32)
    solver = CG(rtol=F32_RTOL, atol=F32_ATOL, max_steps=CG_MAX_STEPS)
    st = {
        "chorin": _chorin,
        "ipc": lambda solver: _ipc(solver=solver),
        "ipc_rotational": lambda solver: _ipc(True, solver),
    }[name](solver)
    ss32 = st.init(m, s32, 0.0, 0.1, PARAMS)
    out32, ss32 = st.step(m, s32, ss32, 0.0, 0.1, PARAMS)
    assert all(a.dtype == jnp.float32 for a in jax.tree.leaves((out32, ss32)) if jnp.issubdtype(a.dtype, jnp.floating))
    m, s = _tg(8)
    st = STEPPERS[name]()
    ss = st.init(m, s, 0.0, 0.1, PARAMS)
    eager = st.step(m, s, ss, 0.0, 0.1, PARAMS)
    jitted = eqx.filter_jit(st.step)(m, s, ss, 0.0, 0.1, PARAMS)
    for a, b in zip(jax.tree.leaves(jitted), jax.tree.leaves(eager), strict=True):
        if jnp.issubdtype(b.dtype, jnp.floating):
            assert_array_roundoff(a, b, n_ops=2 * (8 + _n_solve(m.grid)), dtype=F64, label=f"jit_eager_{name}")


@pytest.mark.parametrize("name", list(STEPPERS))
def test_vmap_matches_loop(name):
    """Batching over viscosities with jax.vmap equals the per-case loop (shape contract under vmap)."""
    m, s = _tg(8)
    st = STEPPERS[name]()
    nus = jnp.asarray([0.05, 0.1])

    def one(nu):
        prm = {"nu": nu}
        return st.step(m, s, st.init(m, s, 0.0, 0.1, prm), 0.0, 0.1, prm)[0]

    out = jax.vmap(one)(nus)
    assert out[0].shape == (2, *s[0].shape)
    assert out[1].shape == (2, *s[1].shape)
    for k in range(2):
        ref = one(nus[k])
        for c in range(2):
            assert_array_roundoff(out[c][k], ref[c], n_ops=2 * (8 + _n_solve(m.grid)), dtype=F64, label="vmap")


# why: idle re-time 2026-11-24 (file 68-70 s over the ~60 s file budget): the two slowest gradient checks run in
# the slow tier (Phase 05 amendment 25); the assertions are unchanged.
_GRAD_SLOW = ("ipc", "ipc_rotational")
_GRAD_PARAMS = [pytest.param(n, marks=pytest.mark.slow) if n in _GRAD_SLOW else n for n in STEPPERS]


@pytest.mark.parametrize("name", _GRAD_PARAMS)
def test_check_grads(name):
    """Forward and reverse derivatives of two steps in the state and nu (lineax CG solves, section 8)."""
    m, s = _tg(8)
    st = STEPPERS[name]()
    dt = 0.1

    def two_steps(u, v, nu):
        prm = {"nu": jnp.asarray(nu)}
        x = (jnp.asarray(u), jnp.asarray(v))  # check_grads evaluates with NumPy arrays
        ss = st.init(m, x, 0.0, dt, prm)
        x, ss = st.step(m, x, ss, 0.0, dt, prm)
        return st.step(m, x, ss, dt, dt, prm)[0]

    check_grads(jax.jit(two_steps), (*s, jnp.asarray(NU)), order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize("name", list(STEPPERS))
def test_no_retracing(name):
    """Repeated jitted steps with the same shapes and dtypes trace once."""
    m, s = _tg(8)
    st = STEPPERS[name]()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def step(x, nu):
        prm = {"nu": nu}
        return st.step(m, x, st.init(m, x, 0.0, 0.1, prm), 0.0, 0.1, prm)[0]

    for k in range(3):
        step(s, jnp.asarray(NU + 0.01 * k))
    assert np.isfinite(float(step(s, jnp.asarray(NU))[0][0, 0]))
