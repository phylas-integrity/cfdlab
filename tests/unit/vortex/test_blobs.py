"""cfdlab.vortex.blobs, cfdlab.vortex.stepping and the blob builders of cfdlab.vortex.cases (contract section 3.9).

Sections: the Gaussian blob velocity against the closed form (Leonard 1980), the chunked dense sum, the inviscid and
core-spreading tendencies, the totals and moments, the semi-discrete linear-impulse identity, ``FloatRK4`` (bitwise
equal to Phase 02 ``RK4`` on float-only states, bool leaves carried, order 4 on the co-rotating pair), the case
builders, then the unit checklist (invalid config, int config, shape/dtype/jit/vmap, check_grads, retracing).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.particles.container import ParticleContainer
from cfdlab.testing.fixtures import LinearDecay
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff
from cfdlab.time.explicit import RK4
from cfdlab.time.integrate import integrate
from cfdlab.vortex.blobs import (
    BlobState,
    GaussianBlobs,
    angular_impulse,
    blob_velocity,
    linear_impulse,
    moment_rotation_rate,
    second_moments,
    total_circulation,
)
from cfdlab.vortex.cases import corotating_pair, counter_rotating_pair, kirchhoff_ellipse, lamb_oseen_lattice
from cfdlab.vortex.stepping import FloatRK4

pytestmark = pytest.mark.unit

C_PAIR = 30  # flops of one blob pair interaction (GaussianBlobs docstring)


def _state(x, gamma, sigma2, vol=None, active=None, dtype=jnp.float64):
    x = jnp.asarray(x, dtype)
    cap = x.shape[0]
    p = ParticleContainer(
        positions=x,
        velocities=jnp.zeros_like(x),
        volumes=jnp.ones(cap, dtype) if vol is None else jnp.asarray(vol, dtype),
        active=jnp.ones(cap, bool) if active is None else jnp.asarray(active, bool),
        overflow=jnp.zeros((), bool),
        ndim=2,
    )
    return BlobState(particles=p, gamma=jnp.asarray(gamma, dtype), sigma2=jnp.asarray(sigma2, dtype))


def _hand_state(dtype=jnp.float64):
    """Five slots, the last inactive (its huge circulation must not contribute)."""
    x = [[0.0, 0.0], [0.3, 0.1], [-0.2, 0.25], [0.15, -0.35], [0.05, 0.05]]
    return _state(
        x, [0.7, -0.4, 0.25, 0.5, 100.0], [0.01, 0.02, 0.015, 0.03, 0.01], active=[1, 1, 1, 1, 0], dtype=dtype
    )


def _np_velocity(pts, xs, gam, s2, live):
    """Closed-form Gaussian blob velocity (Leonard 1980): K(x) = (-x2, x1) (1 - exp(-r^2 / (2 s2))) / (2 pi r^2)."""
    out = np.zeros_like(pts)
    for i, p in enumerate(pts):
        for j in range(len(xs)):
            d = p - xs[j]
            r2 = d @ d
            if not live[j] or r2 == 0.0:
                continue
            f = gam[j] * (1.0 - math.exp(-r2 / (2.0 * s2[j]))) / (2.0 * math.pi * r2)
            out[i] += f * np.array([-d[1], d[0]])
    return out


# --------------------------------------------------------------------------------------------
# blob velocity
# --------------------------------------------------------------------------------------------


def test_blob_velocity_single_blob_closed_form():
    """One blob: u = Gamma (-dy, dx) (1 - exp(-r^2 / (2 sigma^2))) / (2 pi r^2) by hand, and u = 0 at the centre."""
    s = _state([[0.1, -0.2]], [0.7], [0.04])
    pts = jnp.asarray([[0.1, -0.2], [0.4, -0.2], [0.1, 0.3], [-0.5, 0.6]])
    u = blob_velocity(pts, s)
    r2 = np.array([0.0, 0.09, 0.25, 1.0])
    f = np.where(r2 > 0, 0.7 * (1.0 - np.exp(-r2 / 0.08)) / (2.0 * np.pi * np.where(r2 > 0, r2, 1.0)), 0.0)
    d = np.asarray(pts) - np.array([0.1, -0.2])
    expect = f[:, None] * np.stack([-d[:, 1], d[:, 0]], -1)
    assert_array_roundoff(u, expect, n_ops=C_PAIR, dtype="float64", label="blob_velocity_one")
    assert float(jnp.max(jnp.abs(u[0]))) == 0.0
    # tangential speed at r = 0.3 is Gamma (1 - exp(-r^2/(2 s2))) / (2 pi r)
    speed = 0.7 * (1.0 - math.exp(-0.09 / 0.08)) / (2.0 * math.pi * 0.3)
    assert_roundoff(float(u[1, 1]) - speed, scale=speed, n_ops=C_PAIR, dtype="float64", label="blob_speed")


def test_blob_velocity_masks_inactive_and_matches_dense_sum():
    """Superposition over active blobs only (the inactive slot carries Gamma = 100)."""
    s = _hand_state()
    pts = jnp.asarray([[0.0, 0.0], [0.5, 0.5], [-0.3, 0.1]])
    u = blob_velocity(pts, s)
    expect = _np_velocity(
        np.asarray(pts),
        np.asarray(s.particles.positions),
        np.asarray(s.gamma),
        np.asarray(s.sigma2),
        np.asarray(s.particles.active),
    )
    assert_array_roundoff(u, expect, n_ops=C_PAIR * 5, dtype="float64", label="blob_velocity_dense")


def test_blob_velocity_chunked_rows():
    """M x cap above the dense-pair budget goes through the chunked lax.map path; equal to the vectorised oracle."""
    rng = np.random.default_rng(3)
    cap, m = 2048, 3000
    xs = rng.uniform(-1.0, 1.0, (cap, 2))
    gam = rng.standard_normal(cap)
    s2 = rng.uniform(0.01, 0.05, cap)
    pts = rng.uniform(-1.0, 1.0, (m, 2))
    s = _state(xs, gam, s2)
    u = np.asarray(blob_velocity(jnp.asarray(pts), s))
    d = pts[:, None, :] - xs[None, :, :]
    r2 = np.sum(d * d, -1)
    f = gam[None, :] * -np.expm1(-r2 / (2.0 * s2[None, :])) / (2.0 * np.pi * r2)
    expect = np.stack([-np.sum(f * d[..., 1], 1), np.sum(f * d[..., 0], 1)], -1)
    assert u.shape == (m, 2)
    assert_array_roundoff(u, expect, n_ops=C_PAIR * cap, dtype="float64", label="blob_velocity_chunked")


# --------------------------------------------------------------------------------------------
# tendencies, totals, moments
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("nu", [0.0, 1e-3], ids=["inviscid", "core_spreading"])
def test_gaussian_blobs_tendency(nu):
    """Tendency (u, 0, 2 nu) on active slots (Leonard 1980 core spreading), zero on the inactive slot."""
    s = _hand_state()
    model = GaussianBlobs(sigma=0.1, nu=nu, cap=5)
    tend = model.explicit_rhs(s, 0.0, {})
    live = np.asarray(s.particles.active)
    u = np.array(blob_velocity(s.particles.positions, s))
    u[~live] = 0.0
    assert_array_roundoff(tend.particles.positions, u, n_ops=C_PAIR * 5, dtype="float64", label="blob_tend_u")
    assert jnp.array_equal(tend.gamma, jnp.zeros(5))
    assert jnp.array_equal(tend.sigma2, jnp.where(s.particles.active, 2.0 * nu, 0.0))
    assert jnp.array_equal(tend.particles.velocities, jnp.zeros((5, 2)))
    assert jnp.array_equal(tend.particles.volumes, jnp.zeros(5))
    assert jnp.array_equal(tend.particles.active, s.particles.active)
    zero = model.implicit_rhs(s, 0.0, {})
    assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(zero) if leaf.dtype != jnp.bool_)


def test_totals_and_moments_hand_values():
    """Sum Gamma, (sum Gamma y, -sum Gamma x), sum Gamma (|x|^2 + 2 sigma2), J = sum Gamma x x^T over active slots."""
    s = _hand_state()
    live = np.asarray(s.particles.active)
    x, g, s2 = (np.asarray(t)[live] for t in (s.particles.positions, s.gamma, s.sigma2))
    model = GaussianBlobs(sigma=0.1, cap=5)
    n = 8  # flops per slot of the totals
    assert_roundoff(float(total_circulation(s)) - g.sum(), scale=np.abs(g).sum(), n_ops=n, dtype="float64", label="c")
    imp = np.array([np.sum(g * x[:, 1]), -np.sum(g * x[:, 0])])
    assert_array_roundoff(linear_impulse(s), imp, n_ops=n * 5, dtype="float64", label="impulse")
    ang = np.sum(g * (np.sum(x * x, 1) + 2.0 * s2))
    scale = np.sum(np.abs(g) * (np.sum(x * x, 1) + 2.0 * s2))
    assert_roundoff(float(angular_impulse(s)) - ang, scale=scale, n_ops=n * 5, dtype="float64", label="angular")
    jm = np.einsum("i,ij,ik->jk", g, x, x)
    assert_array_roundoff(second_moments(s), jm, n_ops=n * 5, dtype="float64", label="second_moments")
    tot = np.array([g.sum(), *imp])
    assert_array_roundoff(model.conserved_totals(s), tot, n_ops=n * 5, dtype="float64", label="conserved_totals")


def test_moment_rotation_rate_hand_value():
    """(dJ_xy/dt) / (J_xx - J_yy) with dJ_xy/dt = sum Gamma (u_x y + x u_y), u = blob_velocity (dense oracle)."""
    s = _hand_state()
    live = np.asarray(s.particles.active)
    x, g = np.asarray(s.particles.positions), np.asarray(s.gamma)
    u = _np_velocity(x, x, g, np.asarray(s.sigma2), live)
    xl, gl, ul = x[live], g[live], u[live]
    num = np.sum(gl * (ul[:, 0] * xl[:, 1] + xl[:, 0] * ul[:, 1]))
    den = np.sum(gl * xl[:, 0] ** 2) - np.sum(gl * xl[:, 1] ** 2)
    got = float(moment_rotation_rate(s))
    scale = np.sum(np.abs(gl) * (np.abs(ul[:, 0] * xl[:, 1]) + np.abs(xl[:, 0] * ul[:, 1]))) / abs(den)
    assert_roundoff(got - num / den, scale=scale, n_ops=C_PAIR * 25, dtype="float64", label="rotation_rate")


def test_linear_impulse_rate_vanishes_semi_discretely():
    """Pair velocities are antisymmetric for equal cores, so d/dt sum Gamma x = sum Gamma u = 0 (section 3.9)."""
    rng = np.random.default_rng(1)
    x = rng.uniform(-0.5, 0.5, (12, 2))
    g = rng.standard_normal(12)
    s = _state(x, g, np.full(12, 0.02))
    tend = GaussianBlobs(sigma=0.1, nu=1e-3, cap=12).explicit_rhs(s, 0.0, {})
    u = np.asarray(tend.particles.positions)
    rate = np.sum(g[:, None] * u, axis=0)
    scale = float(np.sum(np.abs(g[:, None] * u)))
    assert scale > 0.1
    assert_roundoff(float(np.max(np.abs(rate))), scale=scale, n_ops=C_PAIR * 144, dtype="float64", label="dP_dt")


def test_max_stable_dt_and_ops():
    """max_stable_dt = 0.1 sigma_min / max|u| over active slots; ops_per_step = 4 c_pair cap^2."""
    s = _hand_state()
    model = GaussianBlobs(sigma=0.1, cap=5)
    live = np.asarray(s.particles.active)
    x, g, s2 = (np.asarray(t) for t in (s.particles.positions, s.gamma, s.sigma2))
    u = _np_velocity(x, x, g, s2, live)
    umax = np.max(np.linalg.norm(u[live], axis=1))
    expect = 0.1 * math.sqrt(np.min(np.asarray(s.sigma2)[live])) / umax
    got = float(model.max_stable_dt(s, {}))
    assert_roundoff(got - expect, scale=expect, n_ops=C_PAIR * 25, dtype="float64", label="max_stable_dt")
    assert model.ops_per_step() == 4 * C_PAIR * 25


# --------------------------------------------------------------------------------------------
# FloatRK4
# --------------------------------------------------------------------------------------------


def test_float_rk4_bitwise_equals_rk4_on_float_states():
    """FloatRK4 applies the Phase 02 classical RK4 tableau: bitwise equal to RK4 on a float-only state."""
    y0 = jnp.asarray([1.0, 2.5, -0.75])
    params = {"k": jnp.asarray([1.0, 0.3, 2.0])}
    a, _ = RK4().step(LinearDecay(), y0, None, 0.0, 0.1, params)
    b, ss = FloatRK4().step(LinearDecay(), y0, FloatRK4().init(LinearDecay(), y0, 0.0, 0.1, params), 0.0, 0.1, params)
    assert ss is None
    assert jnp.array_equal(a, b)
    assert FloatRK4.order == 4


def test_float_rk4_carries_bool_leaves():
    """Bool leaves (active, overflow) are carried unchanged; float leaves follow the RK4 stages of the tendency."""
    s = _hand_state()
    s = eqx.tree_at(lambda t: t.particles.overflow, s, jnp.ones((), bool))
    model = GaussianBlobs(sigma=0.1, nu=1e-3, cap=5)
    s1, _ = FloatRK4().step(model, s, None, 0.0, 0.01, {})
    assert jnp.array_equal(s1.particles.active, s.particles.active)
    assert bool(s1.particles.overflow)
    assert s1.particles.active.dtype == jnp.bool_
    dt = 0.01
    k1 = model.explicit_rhs(s, 0.0, {})

    def shift(c, k):
        new = (s.particles.positions + c * k.particles.positions, s.sigma2 + c * k.sigma2)
        return eqx.tree_at(lambda t: (t.particles.positions, t.sigma2), s, new)

    k2 = model.explicit_rhs(shift(0.5 * dt, k1), 0.0, {})
    k3 = model.explicit_rhs(shift(0.5 * dt, k2), 0.0, {})
    k4 = model.explicit_rhs(shift(dt, k3), 0.0, {})
    ks = [k.particles.positions for k in (k1, k2, k3, k4)]
    x1 = s.particles.positions + dt * (ks[0] + 2 * ks[1] + 2 * ks[2] + ks[3]) / 6
    assert_array_roundoff(s1.particles.positions, x1, n_ops=4 * C_PAIR * 25, dtype="float64", label="float_rk4_x")
    s2 = np.where(np.asarray(s.particles.active), np.asarray(s.sigma2) + 2e-3 * dt, np.asarray(s.sigma2))
    assert_array_roundoff(s1.sigma2, s2, n_ops=8, dtype="float64", label="float_rk4_sigma2")


def test_float_rk4_order_corotating_pair():
    """Classical RK4 is order 4 (Kutta 1901): one revolution of the co-rotating pair, N = 32, 64, 128 steps."""
    d, sigma = 1.0, 0.1
    s0 = corotating_pair(d, sigma, 1.0)
    omega = (1.0 - math.exp(-(d**2) / (2 * sigma**2))) / (math.pi * d**2)
    period = 2.0 * math.pi / omega
    model = GaussianBlobs(sigma=sigma, cap=2)
    ns, errs = (32, 64, 128), []
    for n in ns:
        s, _ = integrate(
            model, FloatRK4(), s0, t0=0.0, dt=period / n, n_snapshots=1, recorder=SnapshotRecorder((), n), params={}
        )
        errs.append(float(jnp.max(jnp.abs(s.particles.positions - s0.particles.positions))))
    assert_convergence_order([1.0 / n for n in ns], errs, expected=4.0, reference_abs=0.5, label="float_rk4_corotating")


# --------------------------------------------------------------------------------------------
# case builders
# --------------------------------------------------------------------------------------------


def test_pair_builders():
    """Counter-rotating pair: +gamma at (0, d/2), -gamma at (0, -d/2); co-rotating: gamma at (-+d/2, 0); sigma2."""
    s = counter_rotating_pair(1.0, 0.1, 2.0)
    assert jnp.array_equal(s.particles.positions, jnp.asarray([[0.0, 0.5], [0.0, -0.5]]))
    assert jnp.array_equal(s.gamma, jnp.asarray([2.0, -2.0]))
    c = corotating_pair(0.8, 0.2, 1.5)
    assert jnp.array_equal(c.particles.positions, jnp.asarray([[-0.4, 0.0], [0.4, 0.0]]))
    assert jnp.array_equal(c.gamma, jnp.asarray([1.5, 1.5]))
    for st, sg in ((s, 0.1), (c, 0.2)):
        assert jnp.array_equal(st.sigma2, jnp.full(2, sg * sg))
        assert bool(jnp.all(st.particles.active))
        assert jnp.array_equal(st.particles.volumes, jnp.full(2, 2.0 * math.pi * sg * sg))


@pytest.mark.parametrize("core_ratio", [1.0, 2.0])
def test_kirchhoff_ellipse_lattice(core_ratio):
    """Elliptical-polar midpoint lattice: 4 n_rho^2 blobs on the level sets rho, sum Gamma = pi a b omega exactly."""
    a, b, om, n = 1.0, 0.5, 1.3, 8
    s = kirchhoff_ellipse(a, b, om, n, core_ratio=core_ratio)
    x = np.asarray(s.particles.positions)
    assert x.shape == (4 * n * n, 2)
    rho = np.sqrt((x[:, 0] / a) ** 2 + (x[:, 1] / b) ** 2)
    k = rho * n - 0.5  # level index of each blob, an integer 0..n-1
    assert_array_roundoff(k, np.round(k), n_ops=8, dtype="float64", label="kirchhoff_levels")
    assert np.array_equal(np.bincount(np.round(k).astype(int)), np.full(n, 4 * n))
    g = np.asarray(s.gamma)
    expect = om * a * b * rho * (1.0 / n) * (2.0 * math.pi / (4 * n))
    assert_array_roundoff(g, expect, n_ops=16, dtype="float64", label="kirchhoff_gamma")
    assert_roundoff(g.sum() - math.pi * a * b * om, scale=np.abs(g).sum(), n_ops=g.size, dtype="float64", label="circ")
    assert_array_roundoff(s.sigma2, np.full(g.size, (core_ratio * a / n) ** 2), n_ops=4, dtype="float64", label="s2")
    assert_array_roundoff(s.particles.volumes, g / om, n_ops=16, dtype="float64", label="kirchhoff_volumes")


def test_lamb_oseen_lattice():
    """Lattice k h in [-L, L]^2, Gamma_i = h^2 exp(-r^2 / c0) / (pi c0), cores sigma0 = h (section 3.9)."""
    h, c0, ell = 0.2, 1.0, 3.5
    s = lamb_oseen_lattice(h, c0, ell)
    x = np.asarray(s.particles.positions)
    assert x.shape == (35 * 35, 2)
    assert np.max(np.abs(x)) <= ell
    r2 = np.sum(x * x, 1)
    g = h * h * np.exp(-r2 / c0) / (math.pi * c0)
    assert_array_roundoff(s.gamma, g, n_ops=16, dtype="float64", label="lamb_oseen_gamma")
    assert_array_roundoff(s.sigma2, np.full(x.shape[0], h * h), n_ops=1, dtype="float64", label="lamb_oseen_s2")
    assert_array_roundoff(s.particles.volumes, np.full(x.shape[0], h * h), n_ops=1, dtype="float64", label="vol")
    k = np.arange(-17, 18) * h  # separable lattice sum of the Gaussian, independent of the builder
    total = h * h * np.sum(np.exp(-(k**2) / c0)) ** 2 / (math.pi * c0)
    assert_roundoff(float(jnp.sum(s.gamma)) - total, scale=total, n_ops=x.shape[0], dtype="float64", label="sum")


# --------------------------------------------------------------------------------------------
# unit checklist
# --------------------------------------------------------------------------------------------

_INVALID = {
    "sigma": (lambda: GaussianBlobs(sigma=0.0, cap=2), "sigma"),
    "nu": (lambda: GaussianBlobs(sigma=0.1, nu=-1e-3, cap=2), "nu"),
    "cap": (lambda: GaussianBlobs(sigma=0.1, cap=0), "cap"),
    "pair_d": (lambda: counter_rotating_pair(0.0, 0.1, 1.0), "d"),
    "pair_sigma": (lambda: corotating_pair(1.0, -0.1, 1.0), "sigma"),
    "kirchhoff_n_rho": (lambda: kirchhoff_ellipse(1.0, 0.5, 1.0, 0), "n_rho"),
    "kirchhoff_axes": (lambda: kirchhoff_ellipse(1.0, 0.0, 1.0, 4), "b"),
    "kirchhoff_core_ratio": (lambda: kirchhoff_ellipse(1.0, 0.5, 1.0, 4, core_ratio=0.0), "core_ratio"),
    "lamb_oseen_h": (lambda: lamb_oseen_lattice(0.0, 1.0, 3.5), "h"),
    "lamb_oseen_c0": (lambda: lamb_oseen_lattice(0.2, 0.0, 3.5), "c0"),
    "lamb_oseen_L": (lambda: lamb_oseen_lattice(0.2, 1.0, 0.1), "L"),
}


@pytest.mark.parametrize("rule", list(_INVALID))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules of GaussianBlobs (sigma <= 0, nu < 0) plus stricter checks of the builders."""
    make, field = _INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()


def test_int_config_accepted():
    """Integer configuration equals its float values (static floats coerced by converter=float)."""
    a = GaussianBlobs(sigma=1, nu=0, cap=2)
    assert a == GaussianBlobs(sigma=1.0, nu=0.0, cap=2)
    assert isinstance(a.sigma, float)
    assert isinstance(a.nu, float)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_shape_dtype_jit_vmap(dtype):
    """blob_velocity and explicit_rhs keep shapes and dtype (float32 stays float32); jit, vmap and eager agree."""
    tag = str(np.dtype(dtype))
    s = _hand_state(dtype)
    model = GaussianBlobs(sigma=0.1, nu=1e-3, cap=5)
    pts = jnp.asarray([[0.2, 0.2], [-0.1, 0.4]], dtype)
    u = blob_velocity(pts, s)
    assert u.shape == (2, 2)
    assert u.dtype == dtype
    assert_array_roundoff(jax.jit(blob_velocity)(pts, s), u, n_ops=C_PAIR * 5, dtype=tag, label=f"jit_u_{tag}")
    out = model.explicit_rhs(s, 0.0, {})
    jit_out = eqx.filter_jit(model.explicit_rhs)(s, 0.0, {})
    gs = jnp.stack([s.gamma, 0.5 * s.gamma])
    vm = jax.vmap(lambda g_: model.explicit_rhs(eqx.tree_at(lambda t: t.gamma, s, g_), 0.0, {}))(gs)
    for a, b, c in zip(jax.tree.leaves(out), jax.tree.leaves(jit_out), jax.tree.leaves(vm), strict=True):
        assert a.dtype == b.dtype == c.dtype
        assert c.shape == (2, *a.shape)
        if jnp.issubdtype(a.dtype, jnp.floating):
            assert a.dtype == dtype
            assert_array_roundoff(b, a, n_ops=C_PAIR * 5, dtype=tag, label=f"jit_{tag}")
            assert_array_roundoff(c[0], a, n_ops=C_PAIR * 5, dtype=tag, label=f"vmap_{tag}")
    for f in (total_circulation, linear_impulse, angular_impulse, second_moments, moment_rotation_rate):
        assert f(s).dtype == dtype
    assert model.max_stable_dt(s, {}).dtype == dtype
    s1, _ = FloatRK4().step(model, s, None, 0.0, 0.01, {})
    assert s1.gamma.dtype == s1.sigma2.dtype == s1.particles.positions.dtype == dtype


def test_check_grads():
    """blob_velocity is smooth in the points, blob positions, circulations and cores (section 6): fwd and rev."""
    s = _hand_state()
    pts = jnp.asarray([[0.2, 0.2], [-0.1, 0.4], [0.31, 0.12]])

    def f(p, x, g, s2):
        p, x, g, s2 = (jnp.asarray(a) for a in (p, x, g, s2))
        st = eqx.tree_at(lambda t: (t.particles.positions, t.gamma, t.sigma2), s, (x, g, s2))
        return blob_velocity(p, st)

    check_grads(f, (pts, s.particles.positions, s.gamma, s.sigma2), order=1, modes=("fwd", "rev"))
    model = GaussianBlobs(sigma=0.1, nu=1e-3, cap=5)

    def rhs(x):
        st = eqx.tree_at(lambda t: t.particles.positions, s, jnp.asarray(x))
        return model.explicit_rhs(st, 0.0, {}).particles.positions

    check_grads(rhs, (s.particles.positions,), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted tendencies with equal shapes trace once (eqx.debug.assert_max_traces)."""
    s = _hand_state()
    model = GaussianBlobs(sigma=0.1, nu=1e-3, cap=5)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(g):
        return model.explicit_rhs(eqx.tree_at(lambda t: t.gamma, s, g), 0.0, {}).particles.positions

    jr = jax.jit(run)
    jr(s.gamma)
    jr(2.0 * s.gamma)
