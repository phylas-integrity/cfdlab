"""cfdlab.sph.tvf: transport-velocity SPH (Adami, Hu and Adams 2013) and its TVFKDK stepper (contract section 3.6).

Sections: the forces against a dense NumPy evaluation of the section 3.6 formulas (summation density, pressure,
Morris viscosity, the A = rho v (v~ - v)^T term, the background-pressure acceleration), the dense pair search against
the cell list, one TVFKDK step against its formula, TVF linear momentum at round-off, uniform-state preservation,
hand values of the time step and the flop count, the sticky flags, then the unit checklist (invalid config, int config,
shape/dtype/jit/vmap, check_grads, retracing).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.particles.cell_list import CellListSpec
from cfdlab.particles.container import ParticleContainer
from cfdlab.sph.cases import make_deltawcsph, periodic_box_state, perturbed_lattice
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.kernels import CubicSpline, WendlandC2
from cfdlab.sph.tvf import TVFKDK, TransportVelocitySPH, TVFState, dense_pair_geometry
from cfdlab.sph.walls import SPHState
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

C_PAIR = 160  # flops of one TVF pair interaction (row ops_pair)


def _state(x, v, vol, active=None, dtype=jnp.float64):
    x = jnp.asarray(x, dtype)
    cap, d = x.shape
    c = ParticleContainer(
        positions=x,
        velocities=jnp.asarray(v, dtype),
        volumes=jnp.asarray(vol, dtype),
        active=jnp.ones(cap, bool) if active is None else jnp.asarray(active, bool),
        overflow=jnp.zeros((), bool),
        ndim=d,
    )
    return SPHState(
        particles=c, rho=jnp.ones(cap, dtype), is_wall=jnp.zeros(cap, bool), nl_overflow=jnp.zeros((), bool)
    )


def _model(h, cap, *, spec=None, nu=0.01, eta=0.0, pb=100.0, c0=10.0, box=(1.0, 1.0)):
    return TransportVelocitySPH(
        kernel=WendlandC2(ndim=2),
        eos=TaitEOS(rho0=1.0, c0=c0),
        spec=spec,
        h=h,
        cap=cap,
        nu=nu,
        eta=eta,
        background_pressure=pb,
        box=box,
        ops_pair=C_PAIR,
    )


def _periodic_spec(h, max_neighbours=32):
    return CellListSpec(
        lower=(0.0, 0.0),
        upper=(1.0, 1.0),
        periodic=(True, True),
        cutoff=2.0 * h,
        max_per_cell=16,
        max_neighbours=max_neighbours,
        ndim=2,
    )


def _w(r, h):
    """2D Wendland C2 by hand: W = 7/(4 pi h^2) (1 - q/2)^4 (2q + 1), dW/dr = 7/(4 pi h^3) (-5 q (1 - q/2)^3)."""
    q = r / h
    w = np.where(q < 2.0, 7.0 / (4.0 * np.pi * h**2) * (1.0 - q / 2.0) ** 4 * (2.0 * q + 1.0), 0.0)
    dw = np.where(q < 2.0, 7.0 / (4.0 * np.pi * h**3) * (-5.0 * q * (1.0 - q / 2.0) ** 3), 0.0)
    return w, dw


def _np_forces(x, v, vt, m, live, h, c0, nu, eta, pb, box=1.0, magnitude=False):
    """All-pairs NumPy evaluation of the section 3.6 TVF forces (minimum image), the test oracle.

    With ``magnitude=True`` every pair term enters by its absolute value (the round-off scale of the cancelling sums).
    """
    n = x.shape[0]
    rho = np.ones(n)
    for i in range(n):
        if live[i]:
            rho[i] = m[i] * _w(0.0, h)[0]
            for j in range(n):
                if j != i and live[j]:
                    dd = x[i] - x[j]
                    dd = dd - box * np.round(dd / box)
                    rho[i] += m[j] * _w(math.sqrt(dd @ dd), h)[0]
    p = 1.0 * c0**2 / 7.0 * ((rho / 1.0) ** 7 - 1.0)
    vol = np.where(live, m / rho, 0.0)
    big_a = rho[:, None, None] * v[:, :, None] * (vt - v)[:, None, :]
    f = np.abs if magnitude else (lambda t: t)
    a = np.zeros_like(x)
    abg = np.zeros_like(x)
    for i in range(n):
        for j in range(n):
            if i == j or not (live[i] and live[j]):
                continue
            xij = x[i] - x[j]
            xij = xij - box * np.round(xij / box)
            r = math.sqrt(xij @ xij)
            if not r < 2.0 * h:
                continue
            gw = _w(r, h)[1] * xij / r
            vij = v[i] - v[j]
            a[i] += f(-m[j] * (p[i] / rho[i] ** 2 + p[j] / rho[j] ** 2) * gw)
            coef = nu * (rho[i] + rho[j]) / (rho[i] * rho[j]) * (xij @ gw) / (r * r + eta * eta * h * h)
            a[i] += f(m[j] * coef * vij)
            vv = vol[i] ** 2 + vol[j] ** 2
            a[i] += f(vv * (0.5 * (big_a[i] + big_a[j]) @ gw) / m[i])
            abg[i] += f(-pb * vv * gw / m[i])
    return rho, a, abg


def _hand_state():
    """Six slots on the periodic unit box (two pairs interact across x = 0 and y = 0), the last slot inactive."""
    x = [[0.02, 0.5], [0.95, 0.45], [0.08, 0.55], [0.5, 0.97], [0.55, 0.05], [0.3, 0.3]]
    v = [[0.1, 0.0], [-0.2, 0.3], [0.05, -0.1], [0.3, 0.2], [-0.1, 0.1], [1.0, 1.0]]
    vol = [0.01, 0.012, 0.009, 0.011, 0.01, 0.01]
    return _state(x, v, vol, active=[True] * 5 + [False])


# --------------------------------------------------------------------------------------------
# forces and pair search
# --------------------------------------------------------------------------------------------


def test_forces_match_dense_formulas():
    """Section 3.6 (Adami, Hu and Adams 2013): rho = sum m W, momentum with the A term, a_bg, by hand formulas."""
    s = _hand_state()
    h = 0.06
    model = _model(h, 6, nu=0.01, eta=0.01, pb=50.0)
    v = s.particles.velocities
    vt = v + jnp.asarray([[0.01, -0.02], [0.03, 0.0], [-0.01, 0.02], [0.0, 0.01], [0.02, 0.02], [0.0, 0.0]])
    rho, a, abg = model.forces(s, v, vt)
    x, live = np.asarray(s.particles.positions), np.asarray(s.particles.active)
    m = np.asarray(s.particles.volumes)
    r_np, a_np, b_np = _np_forces(x, np.asarray(v), np.asarray(vt), m, live, h, 10.0, 0.01, 0.01, 50.0)
    a_np[~live], b_np[~live] = 0.0, 0.0
    n_ops = C_PAIR * 6
    assert_array_roundoff(np.asarray(rho)[live], r_np[live], n_ops=n_ops, dtype="float64", label="tvf_rho")
    assert_array_roundoff(a, a_np, n_ops=n_ops, dtype="float64", label="tvf_a")
    assert_array_roundoff(abg, b_np, n_ops=n_ops, dtype="float64", label="tvf_abg")
    assert float(jnp.max(jnp.abs(abg))) > 0.0  # non-vacuous: the periodic pairs contribute


def test_dense_pairs_equal_cell_list():
    """Revision 5: dense_pair_geometry gives the neighbour-list sums term by term (same masked r^2 < (2h)^2 test)."""
    s = periodic_box_state(8, h_ratio=1.3, key=jax.random.key(0), mean_flow=(0.5, 0.2))
    h = 1.3 / 8
    dense, cells = _model(h, 64), _model(h, 64, spec=_periodic_spec(h))
    v = s.particles.velocities
    vt = 1.01 * v
    out_d, out_c = eqx.filter_jit(dense.forces)(s, v, vt), eqx.filter_jit(cells.forces)(s, v, vt)
    for a, b, name in zip(out_d, out_c, ("rho", "a", "abg"), strict=True):
        assert_array_roundoff(a, b, n_ops=C_PAIR * 32, dtype="float64", label=f"dense_vs_cells_{name}")
    pg = dense_pair_geometry(s.particles.positions, s.particles.active, dense.kernel, h, (1.0, 1.0))
    assert pg.j.shape == (64, 64)
    assert int(jnp.sum(pg.mask)) > 0
    assert not bool(jnp.any(jnp.diagonal(pg.mask)))


def test_explicit_rhs_and_init():
    """explicit_rhs = (v, a, 0) at v~ = v (diagnostic); TVFKDK.init caches forces(s, v, v); implicit_rhs = 0."""
    s = _hand_state()
    model = _model(0.06, 6, nu=0.01, eta=0.01)
    v = s.particles.velocities
    _, a, abg = model.forces(s, v, v)
    tend = model.explicit_rhs(s, 0.0, {})
    live = s.particles.active[:, None]
    assert jnp.array_equal(tend.particles.positions, jnp.where(live, v, 0.0))
    assert jnp.array_equal(tend.particles.velocities, a)
    assert jnp.array_equal(tend.rho, jnp.zeros(6))
    assert not bool(tend.nl_overflow)
    ss = TVFKDK().init(model, s, 0.0, 1e-3, {})
    assert isinstance(ss, TVFState)
    assert jnp.array_equal(ss.a, a)
    assert jnp.array_equal(ss.a_bg, abg)
    zero = model.implicit_rhs(s, 0.0, {})
    assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(zero) if leaf.dtype != jnp.bool_)


def test_step_formula():
    """Section 3.6 step: v_half = v + dt/2 a, v~ = v_half + dt/2 a_bg, x' = x + dt v~, forces at x', kick."""
    s = _hand_state()
    model = _model(0.06, 6, nu=0.01, eta=0.01)
    st = TVFKDK()
    dt = 1e-3
    ss = st.init(model, s, 0.0, dt, {})
    s1, ss1 = st.step(model, s, ss, 0.0, dt, {})
    p = s.particles
    vh = p.velocities + 0.5 * dt * ss.a
    vt = vh + 0.5 * dt * ss.a_bg
    x1 = p.positions + dt * vt
    mid = model.merge_state(x1, vh, s.rho, s)
    rho1, a1, abg1 = model.forces(mid, vh, vt)
    assert jnp.array_equal(s1.particles.positions, x1)
    assert jnp.array_equal(s1.particles.velocities, vh + 0.5 * dt * a1)
    assert jnp.array_equal(s1.rho, rho1)
    assert jnp.array_equal(ss1.a, a1)
    assert jnp.array_equal(ss1.a_bg, abg1)
    assert jnp.array_equal(s1.particles.volumes, p.volumes)
    assert TVFKDK.order == 2


def test_stepper_rejects_other_models():
    """TVFKDK needs a TransportVelocitySPH (section 3.6): TypeError otherwise."""
    s = periodic_box_state(4, h_ratio=1.3, key=jax.random.key(0), mean_flow=(0.0, 0.0))
    other = make_deltawcsph()
    with pytest.raises(TypeError, match="TransportVelocitySPH"):
        TVFKDK().init(other, s, 0.0, 1e-3, {})
    with pytest.raises(TypeError, match="TransportVelocitySPH"):
        TVFKDK().step(other, s, TVFState(a=s.particles.velocities, a_bg=s.particles.velocities), 0.0, 1e-3, {})


# --------------------------------------------------------------------------------------------
# conservation and uniform state
# --------------------------------------------------------------------------------------------


def _run(model, s0, dt, n):
    return integrate(model, TVFKDK(), s0, t0=0.0, dt=dt, n_snapshots=1, recorder=SnapshotRecorder((), n), params={})[0]


def test_linear_momentum_roundoff():
    """TVF pair terms are antisymmetric (Adami, Hu and Adams 2013): sum m v conserved to round-off over 20 steps."""
    s0 = periodic_box_state(8, h_ratio=1.5, key=jax.random.key(0), mean_flow=(0.5, 0.2))
    h = 1.5 / 8
    model = _model(h, 64, nu=0.01, eta=0.0, pb=100.0)
    n = 20
    s1 = _run(model, s0, 0.25 * h / 12.0, n)
    p0, p1 = model.total_momentum(s0), model.total_momentum(s1)
    assert float(jnp.min(jnp.abs(p0))) > 0.1  # non-vacuous total, P(0) near the mean flow (0.5, 0.2)
    moved = float(jnp.max(jnp.abs(s1.particles.velocities - s0.particles.velocities)))
    assert moved > 1e-6  # the forces act (the velocities change)
    m = s0.particles.volumes
    scale = max(float(jnp.max(jnp.sum(m[:, None] * jnp.abs(t.particles.velocities), axis=0))) for t in (s0, s1))
    assert_roundoff(
        float(jnp.max(jnp.abs(p1 - p0))),
        scale=scale,
        n_ops=n * model.ops_per_step(),
        dtype="float64",
        label="tvf:momentum",
    )
    assert jnp.array_equal(model.conserved_totals(s1), p1)
    assert not bool(s1.nl_overflow)


def test_uniform_state_preserved():
    """A regular periodic lattice in uniform motion is an exact TVF solution: sum_j gradW_ij = 0 by lattice symmetry."""
    n_lat, n = 8, 10
    h = 1.5 / n_lat
    x0 = perturbed_lattice(n_lat, 2, amplitude=0.0, key=jax.random.key(0))
    u = jnp.asarray([0.5, 0.2])
    s0 = _state(x0, jnp.broadcast_to(u, x0.shape), jnp.full(64, 1.0 / 64))
    model = _model(h, 64, nu=0.01, pb=100.0)
    dt = 0.25 * h / 11.0
    s1 = _run(model, s0, dt, n)
    xs, vs = np.asarray(x0), np.broadcast_to(np.asarray(u), x0.shape)
    m, live = np.full(64, 1.0 / 64), np.ones(64, bool)
    _, a_mag, b_mag = _np_forces(xs, vs, vs, m, live, h, 10.0, 0.01, 0.0, 100.0, magnitude=True)
    assert float(np.max(b_mag)) > 1.0  # non-vacuous: the cancelling background terms are large
    acc = float(np.max(a_mag + b_mag))
    v_scale = float(jnp.max(jnp.abs(u))) + n * dt * acc
    n_ops = n * model.ops_per_step()
    dv = float(jnp.max(jnp.abs(s1.particles.velocities - u)))
    assert_roundoff(dv, scale=v_scale, n_ops=n_ops, dtype="float64", label="uniform_v")
    x_expect = x0 + n * dt * u
    dx = float(jnp.max(jnp.abs(s1.particles.positions - x_expect)))
    assert_roundoff(dx, scale=1.0 + n * dt * v_scale, n_ops=n_ops, dtype="float64", label="uniform_x")
    rho = s1.rho
    assert_roundoff(
        float(jnp.max(rho) - jnp.min(rho)),
        scale=float(jnp.max(rho)),
        n_ops=C_PAIR * 64,
        dtype="float64",
        label="uniform_rho",
    )


# --------------------------------------------------------------------------------------------
# totals, time step, flop count, flags
# --------------------------------------------------------------------------------------------


def test_max_stable_dt_and_ops_hand_values():
    """min(0.25 h / (c0 + max|v|), 0.125 h^2 / nu) (Morris, Fox and Zhu 1997); ops = ops_pair cap k (k = cap dense)."""
    s = _state([[0.1, 0.1], [0.4, 0.1]], [[3.0, 4.0], [0.0, 1.0]], [0.1, 0.1])
    h = 0.1
    acoustic = 0.25 * h / (10.0 + 5.0)
    got = float(_model(h, 2, nu=0.0).max_stable_dt(s, {}))
    assert_roundoff(abs(got - acoustic), scale=acoustic, n_ops=4, dtype="float64", label="dt_acoustic")
    visc = float(_model(h, 2, nu=1.0).max_stable_dt(s, {}))
    assert_roundoff(abs(visc - 0.125 * h * h / 1.0), scale=visc, n_ops=4, dtype="float64", label="dt_viscous")
    assert _model(h, 2).ops_per_step() == C_PAIR * 2 * 2
    assert _model(0.05, 256, spec=_periodic_spec(0.05)).ops_per_step() == C_PAIR * 256 * 32


def test_sticky_overflow_flag():
    """Revision 5 sticky flags: a cell-list overflow found in a TVFKDK step is OR-ed into the state and kept."""
    s0 = periodic_box_state(8, h_ratio=1.3, key=jax.random.key(0), mean_flow=(0.5, 0.2))
    h = 1.3 / 8
    tight = _model(h, 64, spec=_periodic_spec(h, max_neighbours=4))
    s1 = _run(tight, s0, 1e-4, 2)
    assert not bool(s0.nl_overflow)
    # dense pairs never overflow: test_linear_momentum_roundoff asserts the flag stays False
    assert bool(s1.nl_overflow)


# --------------------------------------------------------------------------------------------
# unit checklist
# --------------------------------------------------------------------------------------------


def _kw(**over):
    base = {
        "kernel": WendlandC2(ndim=2),
        "eos": TaitEOS(rho0=1.0, c0=10.0),
        "spec": None,
        "h": 0.1,
        "cap": 4,
        "nu": 0.01,
        "eta": 0.0,
        "background_pressure": 100.0,
        "box": (1.0, 1.0),
        "ops_pair": C_PAIR,
    }
    return {**base, **over}


_OPEN = CellListSpec(
    lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(False, True), cutoff=0.2, max_per_cell=8, max_neighbours=8, ndim=2
)
_INVALID = {
    "h": ({"h": 0.0}, "h"),
    "nu": ({"nu": -1.0}, "nu"),
    "eta": ({"eta": -0.01}, "eta"),
    "background_pressure": ({"background_pressure": -1.0}, "background_pressure"),
    "cap": ({"cap": 0}, "cap"),
    "dense_cap": ({"cap": 1025}, "cap"),
    "ops_pair": ({"ops_pair": 0}, "ops_pair"),
    "kernel_ndim": ({"kernel": CubicSpline(ndim=1), "box": (1.0,)}, "ndim"),
    "spec_ndim": ({"kernel": WendlandC2(ndim=3), "box": (1.0, 1.0, 1.0), "spec": _periodic_spec(0.1)}, "ndim"),
    "box_len": ({"box": (1.0,)}, "box"),
    "box_value": ({"box": (1.0, 0.0)}, "box"),
    "cutoff": ({"spec": _periodic_spec(0.05)}, "cutoff"),
    "periodic": ({"spec": _OPEN}, "periodic"),
    "spec_box": ({"spec": _periodic_spec(0.1), "box": (2.0, 1.0)}, "box"),
}


@pytest.mark.parametrize("rule", list(_INVALID))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules (h <= 0; nu, eta, background_pressure < 0), revision 5 cap > 1024, stricter."""
    over, field = _INVALID[rule]
    with pytest.raises(ValueError, match=field):
        TransportVelocitySPH(**_kw(**over))


def test_int_config_accepted():
    """Integer configuration equals its float values (static floats coerced by converter=float)."""
    a = TransportVelocitySPH(**_kw(h=1, nu=0, eta=0, background_pressure=100, box=(1, 1), eos=TaitEOS(rho0=1, c0=10)))
    b = TransportVelocitySPH(**_kw(h=1.0, nu=0.0, eta=0.0, background_pressure=100.0))
    assert a == b
    assert all(isinstance(getattr(a, f), float) for f in ("h", "nu", "eta", "background_pressure"))
    assert all(isinstance(c, float) for c in a.box)
    assert TransportVelocitySPH(**_kw(kernel=CubicSpline(ndim=2), h=1)).h == 1.0


@pytest.mark.parametrize(
    "dtype",
    [pytest.param(jnp.float32, marks=pytest.mark.slow), jnp.float64],  # float32: measured 16.1 s loaded (amendment 1)
    ids=["float32", "float64"],
)
def test_shape_dtype_jit_vmap(dtype):
    """forces, explicit_rhs and a TVFKDK step keep shapes and dtype (float32 stays float32); jit, vmap, eager agree."""
    tag = str(np.dtype(dtype))
    s = jax.tree.map(lambda t: t.astype(dtype) if jnp.issubdtype(t.dtype, jnp.floating) else t, _hand_state())
    model = _model(0.06, 6, nu=0.01, eta=0.01)
    v = s.particles.velocities
    out = model.forces(s, v, 1.01 * v)
    jit_out = eqx.filter_jit(model.forces)(s, v, 1.01 * v)
    vs = jnp.stack([v, 0.5 * v])
    vm = jax.vmap(lambda v_: model.forces(s, v_, 1.01 * v_))(vs)
    for a, b, c in zip(out, jit_out, vm, strict=True):
        assert a.dtype == b.dtype == c.dtype == dtype
        assert c.shape == (2, *a.shape)
        assert_array_roundoff(b, a, n_ops=C_PAIR * 6, dtype=tag, label=f"jit_{tag}")
        assert_array_roundoff(c[0], a, n_ops=C_PAIR * 6, dtype=tag, label=f"vmap_{tag}")
    assert out[1].shape == (6, 2)
    assert out[0].shape == (6,)
    st = TVFKDK()
    dt = jnp.asarray(1e-3, dtype)
    ss = st.init(model, s, 0.0, dt, {})
    s1, ss1 = eqx.filter_jit(st.step)(model, s, ss, 0.0, dt, {})
    for leaf, ref in zip(jax.tree.leaves((s1, ss1)), jax.tree.leaves((s, ss)), strict=True):
        assert leaf.dtype == ref.dtype
        assert leaf.shape == ref.shape
    assert model.explicit_rhs(s, 0.0, {}).particles.velocities.dtype == dtype
    assert model.max_stable_dt(s, {}).dtype == dtype


@pytest.mark.slow  # measured 14.3 to 18.8 s on the loaded laptop (amendment 1 ruling applies)
def test_check_grads():
    """TVF forces are smooth in x, v and v~ away from q = 2 (pure jnp): forward and reverse check_grads."""
    s = _hand_state()
    model = _model(0.06, 6, nu=0.01, eta=0.01, pb=1.0, c0=1.0)  # moderate magnitudes for the finite differences
    v0 = s.particles.velocities

    def f(x, v, vt):
        st = eqx.tree_at(lambda t: t.particles.positions, s, jnp.asarray(x))
        return model.forces(st, jnp.asarray(v), jnp.asarray(vt))

    # eps: central-difference step (truncation error ~ (eps / h)^2 of the kernel scale h = 0.06), not a tolerance
    check_grads(f, (s.particles.positions, v0, 1.01 * v0), order=1, modes=("fwd", "rev"), eps=1e-6)


def test_no_retrace():
    """Repeated jitted TVFKDK steps with equal shapes trace once (eqx.debug.assert_max_traces)."""
    s = _hand_state()
    model = _model(0.06, 6)
    st = TVFKDK()
    ss = st.init(model, s, 0.0, 1e-3, {})

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(v):
        s_ = eqx.tree_at(lambda t: t.particles.velocities, s, v)
        return st.step(model, s_, ss, 0.0, 1e-3, {})[0].particles.velocities

    jr = jax.jit(run)
    jr(s.particles.velocities)
    jr(2.0 * s.particles.velocities)
