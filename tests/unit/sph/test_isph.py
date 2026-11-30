"""cfdlab.sph.isph: incompressible SPH by exact discrete projection and its first-order stepper (section 3.7).

Sections: the projection against a dense NumPy evaluation of the section 3.7 operators (sum-form gradient G,
difference divergence D, A = G^T V G, b = G^T V v* / dt) and the divergence identity D v = -dt r / V, the right-hand
side scale s_b, one ISPHStepper step against its formula, linear momentum at round-off over the smoke length, the
explicit (viscous) tendency, the time step and flop count, the sticky overflow flag, the SPHState converter, then
the unit checklist (invalid config, int config, shape/dtype/jit/vmap, check_grads of the viscous tendency, retracing).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.linalg.krylov import CG
from cfdlab.particles.cell_list import CellListSpec
from cfdlab.particles.container import ParticleContainer
from cfdlab.sph.cases import periodic_box_state
from cfdlab.sph.isph import ISPH, ISPHState, ISPHStepper, ProjectionResult, isph_state
from cfdlab.sph.kernels import CubicSpline, WendlandC2
from cfdlab.sph.operators import morris_viscosity, pair_geometry
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff, roundoff_atol
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

C_PAIR = 60  # flops of one ISPH pair interaction (row ops_pair)
N_LAT = 8
H = 1.3 / N_LAT  # 3 x 2h = 0.975 < 1: the cell list is valid on the unit box
# Solver settings (inputs of the model under test, not assertion tolerances): the section 3.7 setting
# CG relative 1e-10 and absolute 1e-10 s_b, a loose setting for flag and tracing tests, one float32 can reach.
SOLVER_TOL = 1e-10
LOOSE_TOL = 1e-6
F32_TOL = 1e-4
ZERO = 0.0


def _spec(h, max_neighbours=32):
    return CellListSpec(
        lower=(0.0, 0.0),
        upper=(1.0, 1.0),
        periodic=(True, True),
        cutoff=2.0 * h,
        max_per_cell=16,
        max_neighbours=max_neighbours,
        ndim=2,
    )


def _model(h=H, cap=N_LAT * N_LAT, *, nu=0.01, eta=0.0, solver=None, spec=None, kernel=None):
    return ISPH(
        kernel=WendlandC2(ndim=2) if kernel is None else kernel,
        spec=_spec(h) if spec is None else spec,
        h=h,
        nu=nu,
        eta=eta,
        rho0=1.0,
        solver=CG(rtol=SOLVER_TOL, atol=SOLVER_TOL * 1e-2) if solver is None else solver,
        cap=cap,
        ops_pair=C_PAIR,
    )


def _box_state(mean_flow=(0.5, 0.2), dtype=jnp.float64):
    """8 x 8 perturbed periodic lattice (0.1 dx noise) with a sheared velocity plus the mean flow."""
    s = isph_state(periodic_box_state(N_LAT, h_ratio=1.3, key=jax.random.key(0), mean_flow=mean_flow))
    return jax.tree.map(lambda t: t.astype(dtype) if jnp.issubdtype(t.dtype, jnp.floating) else t, s)


def _w(r, h):
    """2D Wendland C2 by hand: W = 7/(4 pi h^2) (1 - q/2)^4 (2q + 1), dW/dr = 7/(4 pi h^3) (-5 q (1 - q/2)^3)."""
    q = r / h
    w = np.where(q < 2.0, 7.0 / (4.0 * np.pi * h**2) * (1.0 - q / 2.0) ** 4 * (2.0 * q + 1.0), 0.0)
    dw = np.where(q < 2.0, 7.0 / (4.0 * np.pi * h**3) * (-5.0 * q * (1.0 - q / 2.0) ** 3), 0.0)
    return w, dw


def _np_pairs(x, live, h, box=1.0):
    """Dense pair list ``(i, j, grad_i W_ij, x_ij, r)`` with the minimum image (the NumPy oracle's geometry)."""
    out = []
    n = x.shape[0]
    for i in range(n):
        for j in range(n):
            if i == j or not (live[i] and live[j]):
                continue
            xij = x[i] - x[j]
            xij = xij - box * np.round(xij / box)
            r = math.sqrt(xij @ xij)
            if r < 2.0 * h:
                out.append((i, j, _w(r, h)[1] * xij / r, xij, r))
    return out


def _np_grad(pairs, vol, p, n, magnitude=False):
    """(G p)_i = sum_j V_j (p_i + p_j) grad_i W_ij (sum form); |terms| with ``magnitude``."""
    g = np.zeros((n, 2))
    for i, j, gw, _, _ in pairs:
        t = vol[j] * (p[i] + p[j]) * gw
        g[i] += np.abs(t) if magnitude else t
    return g


def _np_div(pairs, vol, u, n, magnitude=False):
    """(D u)_i = sum_j V_j (u_j - u_i) . grad_i W_ij (difference form); sum of |terms| with ``magnitude``."""
    d = np.zeros(n)
    for i, j, gw, _, _ in pairs:
        if magnitude:
            d[i] += vol[j] * np.sum((np.abs(u[j]) + np.abs(u[i])) * np.abs(gw))
        else:
            d[i] += vol[j] * (u[j] - u[i]) @ gw
    return d


def _solver_for(model, s, v, dt):
    """Return the section 3.7 solver setting (relative 1e-10, absolute 1e-10 s_b with s_b = model.rhs_scale)."""
    return CG(rtol=SOLVER_TOL, atol=SOLVER_TOL * float(model.rhs_scale(s, v, dt)))


def _np_setup(s):
    x = np.asarray(s.particles.positions)
    live = np.asarray(s.particles.active)
    vol = np.where(live, np.asarray(s.particles.volumes), 0.0)
    return x, live, vol, _np_pairs(x, live, H)


# --------------------------------------------------------------------------------------------
# projection (Cummins and Rudman 1999 structure, exact discrete form)
# --------------------------------------------------------------------------------------------


@pytest.mark.slow  # measured 55.7 s on the loaded laptop (amendment 1 ruling applies)
def test_projection_matches_dense_formulas():
    """Section 3.7: v = v* - dt G phi with (G^T V G) phi = G^T V v* / dt, and the identity D v = -dt r / V."""
    s = _box_state()
    v_star = s.particles.velocities
    dt = 0.01
    probe = _model()
    model = eqx.tree_at(lambda m: m.solver, probe, _solver_for(probe, s, v_star, dt))
    res = model.project(s, v_star, dt)
    assert isinstance(res, ProjectionResult)
    assert bool(res.solve.converged)
    x, _live, vol, pairs = _np_setup(s)
    n = x.shape[0]
    vs, phi, v = np.asarray(v_star), np.asarray(res.phi), np.asarray(res.v)
    g_phi = _np_grad(pairs, vol, phi, n)
    n_ops = C_PAIR * 32
    v_np = vs - dt * g_phi
    scale_v = float(np.max(np.abs(vs) + dt * _np_grad(pairs, vol, np.abs(phi), n, magnitude=True)))
    assert_roundoff(float(np.max(np.abs(v - v_np))), scale=scale_v, n_ops=n_ops, dtype="float64", label="isph_v")
    b = -vol * _np_div(pairs, vol, vs, n) / dt
    r = b - (-vol * _np_div(pairs, vol, g_phi, n))
    b_mag = vol * _np_div(pairs, vol, vs, n, magnitude=True) / dt
    a_mag = vol * _np_div(pairs, vol, _np_grad(pairs, vol, np.abs(phi), n, magnitude=True), n, magnitude=True)
    s_d = float(np.max(dt * (a_mag + b_mag) / vol))
    dv = _np_div(pairs, vol, v, n)
    defect = float(np.max(np.abs(dv + dt * r / vol)))
    assert_roundoff(defect, scale=s_d, n_ops=4 * n * 32, dtype="float64", label="isph_identity")
    bound = dt * float(np.max(np.abs(r))) / float(np.min(vol)) + roundoff_atol(4 * n * 32, s_d, "float64")
    assert_positive([bound - float(np.max(np.abs(dv)))], scale=s_d, label="isph_divergence_bound")
    assert float(np.max(np.abs(_np_div(pairs, vol, vs, n)))) > 0.1  # non-vacuous: v* is far from solenoidal
    res_np = float(np.max(np.abs(r)))
    assert_roundoff(
        abs(float(res.solve.residual_norm) - res_np),
        scale=float(np.max(b_mag + a_mag)),
        n_ops=n_ops,
        dtype="float64",
        label="isph_residual_norm",
    )


def test_projection_conserves_volume_weighted_velocity():
    """sum_i V_i (G phi)_i = 0 (antisymmetric sum-form gradient): the projection keeps sum V v to round-off."""
    s = _box_state()
    v_star = s.particles.velocities
    dt = 0.01
    probe = _model()
    model = eqx.tree_at(lambda m: m.solver, probe, _solver_for(probe, s, v_star, dt))
    res = model.project(s, v_star, dt)
    vol = s.particles.volumes[:, None]
    p0, p1 = jnp.sum(vol * v_star, axis=0), jnp.sum(vol * res.v, axis=0)
    assert float(jnp.max(jnp.abs(res.v - v_star))) > 1e-3  # non-vacuous: the projection changes v
    scale = max(float(jnp.max(jnp.sum(vol * jnp.abs(w), axis=0))) for w in (v_star, res.v))
    n_ops = int(res.solve.num_steps) * model.ops_per_step()
    assert_roundoff(float(jnp.max(jnp.abs(p1 - p0))), scale=scale, n_ops=n_ops, dtype="float64", label="isph_sum_Vv")


def test_rhs_scale_hand_value():
    """s_b = ||V_i sum_j V_j (|v_j| + |v_i|) . |grad_i W_ij|||_2 / dt (section 4 row), against the NumPy sum."""
    s = _box_state()
    v = s.particles.velocities
    dt = 0.01
    got = float(_model().rhs_scale(s, v, dt))
    x, _live, vol, pairs = _np_setup(s)
    want = float(np.linalg.norm(vol * _np_div(pairs, vol, np.asarray(v), x.shape[0], magnitude=True)) / dt)
    assert want > 1.0
    assert_roundoff(abs(got - want), scale=want, n_ops=C_PAIR * 64 * 32, dtype="float64", label="isph_s_b")


# --------------------------------------------------------------------------------------------
# stepper, tendency, conservation
# --------------------------------------------------------------------------------------------


def _viscous(model, s):
    """Morris viscosity with m = rho0 V and rho = rho0 on the neighbour list of ``s`` (section 3.7)."""
    from cfdlab.particles.cell_list import neighbour_list

    p = s.particles
    nl = neighbour_list(p, model.spec)
    pg = pair_geometry(p.positions, p.active, nl, model.spec, model.kernel, model.h)
    m = jnp.where(p.active, model.rho0 * p.volumes, 0.0)
    rho = jnp.full_like(m, model.rho0)
    return morris_viscosity(pg, m, rho, p.velocities, nu=model.nu, eta=model.eta, h=model.h)


def test_step_formula():
    """Section 3.7 step: v* = v + dt (Morris + g), v' = project(v*), x' = x + dt v' (first order)."""
    s = _box_state()
    model = _model(nu=0.01, eta=0.01)
    st = ISPHStepper()
    dt = 0.01
    params = {"g": (0.0, -1.0)}
    assert st.init(model, s, 0.0, dt, params) is None
    s1, ss1 = st.step(model, s, None, 0.0, dt, params)
    assert ss1 is None
    v_star = s.particles.velocities + dt * (_viscous(model, s) + jnp.asarray([0.0, -1.0]))
    res = model.project(s, v_star, dt)
    assert jnp.array_equal(s1.particles.velocities, res.v)
    assert jnp.array_equal(s1.particles.positions, s.particles.positions + dt * res.v)
    assert jnp.array_equal(s1.particles.volumes, s.particles.volumes)
    assert not bool(s1.nl_overflow)
    assert ISPHStepper.order == 1


def test_explicit_rhs_and_implicit_zero():
    """explicit_rhs = (v, Morris + g) (the viscous tendency; the projection belongs to the stepper); implicit = 0."""
    s = _box_state()
    model = _model(nu=0.01, eta=0.01)
    tend = model.explicit_rhs(s, 0.0, {"g": (0.0, -2.0)})
    assert jnp.array_equal(tend.particles.positions, s.particles.velocities)
    want = _viscous(model, s) + jnp.asarray([0.0, -2.0])
    assert_array_roundoff(tend.particles.velocities, want, n_ops=C_PAIR * 32, dtype="float64", label="isph_rhs")
    assert float(jnp.max(jnp.abs(_viscous(model, s)))) > 1e-3  # non-vacuous viscous term
    assert jnp.array_equal(tend.particles.volumes, jnp.zeros_like(s.particles.volumes))
    assert not bool(tend.nl_overflow)
    zero = model.implicit_rhs(s, 0.0, {})
    assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(zero) if leaf.dtype != jnp.bool_)


def _run(model, s0, dt, n, params=None):
    rec = SnapshotRecorder((), n)
    return integrate(model, ISPHStepper(), s0, t0=0.0, dt=dt, n_snapshots=1, recorder=rec, params=params or {})[0]


def test_linear_momentum_roundoff():
    """Antisymmetric sum-form gradient and symmetric Morris term: sum m v conserved to round-off over 10 steps."""
    s0 = _box_state()
    dt, n = 0.01, 10
    probe = _model(nu=0.01)
    model = eqx.tree_at(lambda m: m.solver, probe, _solver_for(probe, s0, s0.particles.velocities, dt))
    s1 = _run(model, s0, dt, n)
    p0, p1 = model.conserved_totals(s0), model.conserved_totals(s1)
    assert float(jnp.min(jnp.abs(p0))) > 0.1  # non-vacuous total, P(0) near the mean flow (0.5, 0.2)
    assert float(jnp.max(jnp.abs(s1.particles.velocities - s0.particles.velocities))) > 1e-3
    m = s0.particles.volumes
    scale = max(float(jnp.max(jnp.sum(m[:, None] * jnp.abs(t.particles.velocities), axis=0))) for t in (s0, s1))
    assert_roundoff(
        float(jnp.max(jnp.abs(p1 - p0))),
        scale=scale,
        n_ops=n * model.ops_per_step(),
        dtype="float64",
        label="isph:momentum",
    )
    assert not bool(s1.nl_overflow)


def test_max_stable_dt_and_ops_hand_values():
    """min(0.25 h / max|v|, 0.125 h^2 / nu, 0.25 sqrt(h / |g|)), terms dropping when zero; ops = ops_pair cap k."""
    c = ParticleContainer(
        positions=jnp.asarray([[0.1, 0.1], [0.4, 0.1]]),
        velocities=jnp.asarray([[3.0, 4.0], [0.0, 1.0]]),
        volumes=jnp.asarray([0.1, 0.1]),
        active=jnp.ones(2, bool),
        overflow=jnp.zeros((), bool),
        ndim=2,
    )
    s = ISPHState(particles=c, nl_overflow=jnp.zeros((), bool))
    h = 0.1
    adv = 0.25 * h / 5.0
    got = float(_model(h, 2, nu=0.0).max_stable_dt(s, {}))
    assert_roundoff(abs(got - adv), scale=adv, n_ops=4, dtype="float64", label="dt_advective")
    visc = 0.125 * h * h / 1.0
    got = float(_model(h, 2, nu=1.0).max_stable_dt(s, {}))
    assert_roundoff(abs(got - visc), scale=visc, n_ops=4, dtype="float64", label="dt_viscous")
    body = 0.25 * math.sqrt(h / 400.0)
    got = float(_model(h, 2, nu=0.0).max_stable_dt(s, {"g": (0.0, -400.0)}))
    assert_roundoff(abs(got - body), scale=body, n_ops=4, dtype="float64", label="dt_body")
    still = eqx.tree_at(lambda q: q.particles.velocities, s, jnp.zeros((2, 2)))
    assert math.isinf(float(_model(h, 2, nu=0.0).max_stable_dt(still, {})))
    assert _model(h, 2).ops_per_step() == C_PAIR * 2 * 32
    assert _model(0.05, 256, spec=_spec(0.05, 64)).ops_per_step() == C_PAIR * 256 * 64


def test_sticky_overflow_flag():
    """Section 3.2 rule: an overflow of the list built in an ISPHStepper step is OR-ed into nl_overflow and kept."""
    s0 = _box_state()
    tight = _model(
        spec=_spec(H, max_neighbours=4), solver=CG(rtol=LOOSE_TOL, atol=LOOSE_TOL, max_steps=50, throw=False)
    )
    s1 = _run(tight, s0, 1e-3, 2)
    assert not bool(s0.nl_overflow)
    assert bool(s1.nl_overflow)


@pytest.mark.slow  # measured 13.3 s on the loaded laptop (amendment 1 ruling applies)
def test_isph_state_converter():
    """isph_state keeps the container and the flag of an SPHState (densities and the wall mask are dropped)."""
    s = periodic_box_state(4, h_ratio=1.3, key=jax.random.key(0), mean_flow=(0.5, 0.2))
    q = isph_state(s)
    assert isinstance(q, ISPHState)
    assert q.particles is s.particles
    assert q.nl_overflow is s.nl_overflow
    walled = eqx.tree_at(lambda t: t.is_wall, s, s.is_wall.at[0].set(True))
    with pytest.raises(ValueError, match="wall"):
        isph_state(walled)


# --------------------------------------------------------------------------------------------
# unit checklist
# --------------------------------------------------------------------------------------------


def _kw(**over):
    base = {
        "kernel": WendlandC2(ndim=2),
        "spec": _spec(0.1),
        "h": 0.1,
        "nu": 0.01,
        "eta": 0.0,
        "rho0": 1.0,
        "solver": CG(rtol=SOLVER_TOL, atol=SOLVER_TOL),
        "cap": 4,
        "ops_pair": C_PAIR,
    }
    return {**base, **over}


_SPEC_1D = CellListSpec(
    lower=(0.0,), upper=(1.0,), periodic=(True,), cutoff=0.2, max_per_cell=8, max_neighbours=8, ndim=1
)
_INVALID = {
    "h": ({"h": 0.0}, "h"),
    "nu": ({"nu": -1.0}, "nu"),
    "eta": ({"eta": -0.01}, "eta"),
    "rtol": ({"solver": CG(rtol=ZERO, atol=SOLVER_TOL)}, "rtol"),
    "atol": ({"solver": CG(rtol=SOLVER_TOL, atol=ZERO)}, "atol"),
    "rho0": ({"rho0": 0.0}, "rho0"),
    "cap": ({"cap": 0}, "cap"),
    "ops_pair": ({"ops_pair": 0}, "ops_pair"),
    "kernel_ndim": ({"kernel": CubicSpline(ndim=1), "spec": _SPEC_1D}, "ndim"),
    "spec_ndim": ({"kernel": WendlandC2(ndim=3)}, "ndim"),
    "cutoff": ({"spec": _spec(0.05)}, "cutoff"),
}


@pytest.mark.parametrize("rule", list(_INVALID))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules (h <= 0; nu, eta < 0; rtol, atol <= 0), revision 5 eta, and stricter rules."""
    over, field = _INVALID[rule]
    with pytest.raises(ValueError, match=field):
        ISPH(**_kw(**over))


def test_int_config_accepted():
    """Integer configuration equals its float values (static floats coerced by converter=float)."""
    big = CellListSpec(
        lower=(0.0, 0.0),
        upper=(10.0, 10.0),
        periodic=(True, True),
        cutoff=2.0,
        max_per_cell=8,
        max_neighbours=8,
        ndim=2,
    )
    a = ISPH(**_kw(spec=big, h=1, nu=0, eta=0, rho0=1))
    b = ISPH(**_kw(spec=big, h=1.0, nu=0.0, eta=0.0, rho0=1.0))
    assert a == b
    assert all(isinstance(getattr(a, f), float) for f in ("h", "nu", "eta", "rho0"))


@pytest.mark.parametrize(
    "dtype",
    [pytest.param(jnp.float32, marks=pytest.mark.slow), pytest.param(jnp.float64, marks=pytest.mark.slow)],
    ids=["float32", "float64"],
)  # measured 74.1 s and 26.7 s on the loaded laptop (amendment 1 ruling applies)
def test_shape_dtype_jit_vmap(dtype):
    """project, explicit_rhs and a step keep shapes and dtype (float32 stays float32); jit, vmap, eager agree (rhs)."""
    tag = str(np.dtype(dtype))
    s = _box_state(dtype=dtype)
    model = _model(solver=CG(rtol=F32_TOL, atol=F32_TOL, max_steps=40, throw=False))
    v = s.particles.velocities
    dt = jnp.asarray(0.01, dtype)
    res = model.project(s, v, dt)
    res_jit = eqx.filter_jit(model.project)(s, v, dt)
    vm = jax.vmap(lambda v_: model.project(s, v_, dt).v)(jnp.stack([v, 0.5 * v]))
    assert res.v.dtype == res.phi.dtype == res_jit.v.dtype == vm.dtype == dtype
    assert res.v.shape == (64, 2)
    assert res.phi.shape == (64,)
    assert vm.shape == (2, 64, 2)
    # an unconverged CG amplifies rounding differences between programs, so agreement is checked on the tendency
    rhs = model.explicit_rhs
    tend = rhs(s, 0.0, {})
    tend_jit = eqx.filter_jit(rhs)(s, 0.0, {})

    def with_v(v_):
        return rhs(eqx.tree_at(lambda q: q.particles.velocities, s, v_), 0.0, {}).particles.velocities

    tend_vm = jax.vmap(with_v)(jnp.stack([v, 0.5 * v]))
    a = tend.particles.velocities
    assert a.dtype == tend_jit.particles.velocities.dtype == tend_vm.dtype == dtype
    assert tend_vm.shape == (2, 64, 2)
    assert_array_roundoff(tend_jit.particles.velocities, a, n_ops=C_PAIR * 32, dtype=tag, label=f"jit_{tag}")
    assert_array_roundoff(tend_vm[0], a, n_ops=C_PAIR * 32, dtype=tag, label=f"vmap_{tag}")
    assert bool(jnp.all(jnp.isfinite(res_jit.v)))
    s1, _ = eqx.filter_jit(ISPHStepper().step)(model, s, None, 0.0, dt, {})
    for leaf, ref in zip(jax.tree.leaves(s1), jax.tree.leaves(s), strict=True):
        assert leaf.dtype == ref.dtype
        assert leaf.shape == ref.shape
    assert model.max_stable_dt(s, {}).dtype == dtype
    assert model.rhs_scale(s, v, dt).dtype == dtype
    assert model.conserved_totals(s).dtype == dtype


@pytest.mark.slow  # measured 13.3 s on the loaded laptop (amendment 1 ruling applies)
def test_check_grads_viscous_tendency():
    """The viscous tendency (Morris 1997) is smooth in x and v away from q = 2: forward and reverse check_grads.

    The projection is not differentiated here: the row declares no AD mode (contract section 6, open question 5).
    """
    s = _box_state()
    model = _model(nu=0.01, eta=0.01)

    def f(x, v):
        p = eqx.tree_at(lambda t: (t.particles.positions, t.particles.velocities), s, (jnp.asarray(x), jnp.asarray(v)))
        return model.explicit_rhs(p, 0.0, {}).particles.velocities

    # eps: central-difference step (truncation error ~ (eps / h)^2 of the kernel scale h = 0.16), not a tolerance
    check_grads(f, (s.particles.positions, s.particles.velocities), order=1, modes=("fwd", "rev"), eps=1e-6)


def test_no_retrace():
    """Repeated jitted ISPHStepper steps with equal shapes trace once (eqx.debug.assert_max_traces)."""
    s = _box_state()
    model = _model(solver=CG(rtol=LOOSE_TOL, atol=LOOSE_TOL, max_steps=50, throw=False))
    st = ISPHStepper()

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(v):
        s_ = eqx.tree_at(lambda t: t.particles.velocities, s, v)
        return st.step(model, s_, None, 0.0, 1e-3, {})[0].particles.velocities

    jr = jax.jit(run)
    jr(s.particles.velocities)
    jr(2.0 * s.particles.velocities)
