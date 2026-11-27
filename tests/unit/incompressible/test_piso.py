"""Unit tests of cfdlab.incompressible.piso (contract docs/design/phase-05.md sections 4.9, 8 and 10).

PISO (Issa 1986, doi:10.1016/0021-9991(86)90099-9) with Rhie-Chow face fluxes (Rhie and Chow 1983,
doi:10.2514/3.8284) on the periodic collocated model: declared time order 1, the uniform-flow fixed point, the
BDF1 start (the started BDF2 step from equal history is BDF1 with ``dt / 1.5``), discrete face-flux continuity
after every step, compatibility with ``cfdlab.time.integrate``, the Q3 condition that the Taylor-Green errors
(Taylor and Green 1937, doi:10.1098/rspa.1937.0036) at ``dt = h/16`` and ``h/32`` agree within
``PISO_DT_AGREEMENT`` at ``n = 16, 32, 64`` (docs/decisions/references.md), and the D4 checklist (dtype, jit,
vmap, check_grads, retracing, invalid configuration). PISO runs at ``nu = 0.1``.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.incompressible.collocated import make_collocated
from cfdlab.incompressible.piso import PISO, PISOState
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.krylov import CG, GMRES
from cfdlab.testing.problems import LinearTest
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_within_band
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

F64 = jnp.float64
NU = 0.1
PARAMS = {"nu": NU}
GMRES_RTOL = 1.0e-13  # amendment 12: momentum GMRES relative 1e-13, absolute zero (solver configuration)
CG_RTOL = 1.0e-12
CG_ATOL = 1.0e-13  # lineax tests componentwise in |b| and |y|: zero absolute never converges on a divergence
KRYLOV_ZERO = 0.0
PISO_DT_AGREEMENT = 0.10  # Q3 condition, docs/decisions/references.md (P05-C02)


def _dense(n_correctors=2):
    lu = DenseLU(throw=False)
    return PISO(momentum_solver=lu, pressure_solver=lu, n_correctors=n_correctors)


def _krylov():
    return PISO(
        momentum_solver=GMRES(rtol=GMRES_RTOL, atol=KRYLOV_ZERO, max_steps=500),
        pressure_solver=CG(rtol=CG_RTOL, atol=CG_ATOL, max_steps=20000),
        n_correctors=2,
    )


def _tg(n=16, dtype=F64):
    """Model and Taylor-Green state at t = 0 (cell values, exact pressure, exact face-normal velocities)."""
    m = make_collocated(shape=(n, n))
    c = m.grid.coordinates("cell").astype(dtype)
    x, y = c[..., 0], c[..., 1]
    h = m.grid.spacing[0]
    u, v = jnp.sin(x) * jnp.cos(y), -jnp.cos(x) * jnp.sin(y)
    p = 0.25 * (jnp.cos(2 * x) + jnp.cos(2 * y))
    fe = jnp.sin(x + h / 2) * jnp.cos(y)
    fn = -jnp.cos(x) * jnp.sin(y + h / 2)
    return m, (u, v, p, fe, fn)


def _run(stepper, m, s, dt, n_steps, params=PARAMS):
    ss = stepper.init(m, s, 0.0, dt, params)

    @eqx.filter_jit
    def go(s, ss):
        def body(c, _):
            return stepper.step(m, c[0], c[1], 0.0, dt, params), None

        return jax.lax.scan(body, (s, ss), None, length=n_steps)[0]

    return go(s, ss)


def _div(m, fe, fn):
    hx, hy = m.grid.spacing
    return (fe - jnp.roll(fe, 1, 0)) / hx + (fn - jnp.roll(fn, 1, 1)) / hy


def test_declared_time_order_is_one():
    """Contract section 4.9 and Q3: the claimed time order is 1 (corrector splitting error)."""
    assert PISO.order == 1


def test_uniform_flow_is_a_fixed_point():
    """Hand case: uniform (U, V), constant p and F = (U, V) are an exact discrete solution for any dt."""
    m = make_collocated(shape=(8, 8))
    one = jnp.ones(m.grid.shape)
    s0 = (0.6 * one, -0.3 * one, 2.0 * one, 0.6 * one, -0.3 * one)
    s, _ = _run(_dense(), m, s0, 0.1, 3)
    # the pressure solve returns the zero-mean representative (gauge); compare p up to its mean
    got = (s[0], s[1], s[2] - jnp.mean(s[2]), s[3], s[4])
    ref = (s0[0], s0[1], jnp.zeros_like(one), s0[3], s0[4])
    for a, b, name in zip(got, ref, ("u", "v", "p", "fe", "fn"), strict=True):
        # scale: the largest field value (2, the constant pressure); n_ops: 3 steps of dense solves on 64 unknowns
        assert_roundoff(float(jnp.max(jnp.abs(a - b))), scale=2.0, n_ops=3 * 64, dtype=F64, label=f"uniform_{name}")


def test_first_step_is_bdf1():
    """The started BDF2 step with s_{n-1} = s_n equals the BDF1 start with dt / 1.5 (same (3/2, 3/2) weights)."""
    m, s = _tg(8)
    piso = _dense()
    dt = m.grid.spacing[0] / 4
    ss0 = piso.init(m, s, 0.0, dt, PARAMS)
    assert isinstance(ss0, PISOState)
    assert not bool(ss0.started)
    s_bdf1, ss1 = piso.step(m, s, ss0, 0.0, dt / 1.5, PARAMS)
    assert bool(ss1.started)
    for a, b in zip(ss1.previous, s, strict=True):
        assert float(jnp.max(jnp.abs(a - b))) == 0.0
    s_bdf2, _ = piso.step(m, s, PISOState(previous=s, started=jnp.asarray(True)), 0.0, dt, PARAMS)
    for a, b in zip(s_bdf2, s_bdf1, strict=True):
        assert_array_roundoff(a, b, n_ops=2 * 64 * 8, dtype=F64, label="bdf1_start")


def test_piso_divergence():
    """Discrete continuity: div F = 0 after every PISO step (pressure equation solved exactly by dense LU)."""
    m, s = _tg(16)
    piso = _dense()
    h = m.grid.spacing[0]
    dt = h / 16
    ss = piso.init(m, s, 0.0, dt, PARAMS)
    step = eqx.filter_jit(piso.step)
    for _ in range(4):
        s, ss = step(m, s, ss, 0.0, dt, PARAMS)
        fe, fn = s[3], s[4]
        scale = 2 * (float(jnp.max(jnp.abs(fe))) + float(jnp.max(jnp.abs(fn)))) / h
        assert_roundoff(
            float(jnp.max(jnp.abs(_div(m, fe, fn)))), scale=scale, n_ops=16 * 16, dtype=F64, label="piso_div"
        )


def _tg_error(n, frac):
    """Max cell error of (u, v) against Taylor-Green at T = 1 with dt = T / ceil(T / (frac h))."""
    m, s = _tg(n)
    h = m.grid.spacing[0]
    n_steps = math.ceil(1.0 / (frac * h))
    s1, _ = _run(_krylov(), m, s, 1.0 / n_steps, n_steps)
    decay = math.exp(-2 * NU)
    return max(float(jnp.max(jnp.abs(s1[0] - decay * s[0]))), float(jnp.max(jnp.abs(s1[1] - decay * s[1]))))


@pytest.mark.slow
@pytest.mark.parametrize("n", [16, 32, 64])
def test_dt_agreement(n):
    """Q3 condition (order 1 declared): Taylor-Green errors at dt = h/16 and h/32 agree within 10 percent.

    Prototype ratios e(h/32)/e(h/16): 0.946, 1.052, 1.078 at n = 16, 32, 64 (contract section 10, P05-C02).
    """
    ratio = _tg_error(n, 1 / 32) / _tg_error(n, 1 / 16)
    assert_within_band(ratio, ref=1.0, band=PISO_DT_AGREEMENT, label=f"piso_dt_agreement_n{n}", band_kind="proposed")


def test_integrate_matches_manual_loop():
    """cfdlab.time.integrate drives PISO (static corrector count, scan-compatible state) like a manual loop."""
    m, s = _tg(8)
    piso = _dense()
    dt = m.grid.spacing[0] / 8
    final, _ = integrate(
        m, piso, s, t0=0.0, dt=dt, n_snapshots=2, recorder=SnapshotRecorder(observables=(), every=2), params=PARAMS
    )
    ref, _ = _run(piso, m, s, dt, 4)
    for a, b in zip(final, ref, strict=True):
        assert_array_roundoff(a, b, n_ops=4 * 64 * 8, dtype=F64, label="piso_integrate")


def _bad_config(rule):
    lu = DenseLU(throw=False)
    if rule == "n_correctors_zero":
        return lambda: PISO(momentum_solver=lu, pressure_solver=lu, n_correctors=0)
    other = LinearTest(part="explicit")
    piso = _dense()
    m, s = _tg(8)
    if rule == "init_model":
        return lambda: piso.init(other, s, 0.0, 0.1, PARAMS)
    ss = piso.init(m, s, 0.0, 0.1, PARAMS)
    return lambda: piso.step(other, s, ss, 0.0, 0.1, PARAMS)


BAD = {
    "n_correctors_zero": "n_correctors",
    "init_model": "CollocatedNavierStokes",
    "step_model": "CollocatedNavierStokes",
}


@pytest.mark.parametrize("rule", list(BAD))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules: n_correctors >= 1; init and step require a CollocatedNavierStokes."""
    with pytest.raises(ValueError, match=BAD[rule]):
        _bad_config(rule)()


def test_float32_preserved_and_jit_matches_eager():
    """Dtype contract: float32 states stay float32; jit and eager steps agree to round-off."""
    m, s32 = _tg(8, jnp.float32)
    piso = _dense()
    out32, _ = piso.step(m, s32, piso.init(m, s32, 0.0, 0.1, PARAMS), 0.0, 0.1, PARAMS)
    assert all(a.dtype == jnp.float32 for a in out32)
    m, s = _tg(8)
    ss = piso.init(m, s, 0.0, 0.1, PARAMS)
    eager, _ = piso.step(m, s, ss, 0.0, 0.1, PARAMS)
    jitted, _ = eqx.filter_jit(piso.step)(m, s, ss, 0.0, 0.1, PARAMS)
    for a, b in zip(jitted, eager, strict=True):
        assert_array_roundoff(a, b, n_ops=64 * 8, dtype=F64, label="piso_jit_eager")


def test_vmap_matches_loop():
    """Batching over viscosities with jax.vmap equals the per-case loop (shape contract under vmap)."""
    m, s = _tg(8)
    piso = _dense()
    nus = jnp.asarray([0.05, 0.1])

    def one(nu):
        prm = {"nu": nu}
        return piso.step(m, s, piso.init(m, s, 0.0, 0.1, prm), 0.0, 0.1, prm)[0]

    out = jax.vmap(one)(nus)
    assert all(o.shape == (2, 8, 8) for o in out)
    for k in range(2):
        ref = one(nus[k])
        for c in range(5):
            assert_array_roundoff(out[c][k], ref[c], n_ops=64 * 8, dtype=F64, label="piso_vmap")


@pytest.mark.slow
def test_check_grads():
    """Forward and reverse derivatives of one started step in the state and nu (lineax solves, section 8)."""
    m, s = _tg(6)
    piso = _dense()
    dt = 0.1

    def step(u, v, p, fe, fn, nu):
        st = tuple(jnp.asarray(a) for a in (u, v, p, fe, fn))
        ss = PISOState(previous=st, started=jnp.asarray(True))
        return piso.step(m, st, ss, 0.0, dt, {"nu": jnp.asarray(nu)})[0]

    check_grads(step, (*s, 0.1), order=1, modes=["fwd", "rev"])


def test_no_retracing():
    """Repeated jitted steps with the same shapes and dtypes trace once."""
    m, s = _tg(8)
    piso = _dense()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def step(st, nu):
        prm = {"nu": nu}
        return piso.step(m, st, piso.init(m, st, 0.0, 0.1, prm), 0.0, 0.1, prm)[0]

    for k in range(3):
        step(s, jnp.asarray(NU + 0.01 * k))
    assert np.isfinite(float(step(s, jnp.asarray(NU))[0][0, 0]))
