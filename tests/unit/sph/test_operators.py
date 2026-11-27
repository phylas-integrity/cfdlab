"""cfdlab.sph.operators: gathered pair geometry and the SPH pair sums of contract section 3.4.

Sections: hand values on a two-particle pair, pair_geometry against a dense O(cap^2) NumPy pair search, every
operator against its dense NumPy sum, pair-term (anti)symmetry on an isolated pair, linear and angular momentum of
the pair sums (with the Morris angular and non-symmetric Morris linear-momentum negative controls), the
gradient_sum / divergence_difference adjoint, masking of inactive slots, then the unit checklist (invalid config,
int config, shape/dtype/jit/vmap, check_grads, retracing).
"""

import functools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.particles.cell_list import CellListSpec, neighbour_list
from cfdlab.particles.container import ParticleContainer
from cfdlab.sph.kernels import CubicSpline, WendlandC2
from cfdlab.sph.operators import (
    PairGeometry,
    artificial_viscosity,
    continuity_rate,
    delta_sph_rate,
    divergence_difference,
    gradient_sum,
    morris_viscosity,
    pair_geometry,
    pressure_acceleration,
)
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

C_PAIR = 24  # flop count bound of one pair term (gather, pair vector, kernel gradient, coefficient, product)
ALPHA, C0, NU, ETA, DELTA = 0.5, 10.0, 0.01, 0.1, 0.1
CLOUDS = [(2, True), (2, False), (3, True), (3, False)]
CLOUD_IDS = ["2d-periodic", "2d-bounded", "3d-periodic", "3d-bounded"]


def _container(x, active):
    x = jnp.asarray(x)
    return ParticleContainer(
        positions=x,
        velocities=jnp.zeros_like(x),
        volumes=jnp.ones(x.shape[:1], x.dtype),
        active=jnp.asarray(active, bool),
        overflow=jnp.zeros((), bool),
        ndim=x.shape[1],
    )


@functools.cache
def _cloud(d, periodic, n_side=8, n_inactive=3, dtype="float64"):
    """Jittered lattice of n_side^d particles in [0, 1]^d (h = 1.3 dx) plus inactive slots with rho = 0."""
    rng = np.random.default_rng(10 * d + int(periodic))
    dx = 1.0 / n_side
    h = 1.3 * dx
    idx = np.stack(np.meshgrid(*[np.arange(n_side)] * d, indexing="ij"), axis=-1).reshape(-1, d)
    x = (idx + 0.5 + rng.uniform(-0.2, 0.2, idx.shape)) * dx
    n = x.shape[0]
    x = np.concatenate([x, rng.uniform(0.1, 0.9, (n_inactive, d))])
    active = np.arange(n + n_inactive) < n
    spec = CellListSpec(
        lower=(0.0,) * d,
        upper=(1.0,) * d,
        periodic=(periodic,) * d,
        cutoff=2.0 * h,
        max_per_cell=16 if d == 2 else 48,
        max_neighbours=40 if d == 2 else 128,
        ndim=d,
    )
    kernel = WendlandC2(ndim=d)
    m = dx**d * (1.0 + 0.2 * rng.uniform(size=n + n_inactive))
    rho = np.where(active, 1.0 + 0.1 * rng.uniform(-1.0, 1.0, n + n_inactive), 0.0)
    f = {
        "m": m,
        "rho": rho,
        "p": rng.normal(size=n + n_inactive),
        "v": rng.normal(size=(n + n_inactive, d)),
        "V": np.where(active, m / np.where(active, rho, 1.0), 0.0),
    }
    xj = jnp.asarray(x, dtype)
    nl = eqx.filter_jit(neighbour_list)(_container(xj, active), spec)
    assert not bool(nl.overflow)
    pg = eqx.filter_jit(pair_geometry)(xj, jnp.asarray(active), nl, spec, kernel, h)
    fj = {key: jnp.asarray(val, dtype) for key, val in f.items()}
    return {"x": x, "active": active, "spec": spec, "kernel": kernel, "h": h, "f": f, "fj": fj, "nl": nl, "pg": pg}


def _dense_pairs(c):
    """Dense O(cap^2) pair search in NumPy (minimum image, r^2 < (2h)^2, both active, i != j)."""
    x, active, spec, h = c["x"], c["active"], c["spec"], c["h"]
    d = x[:, None, :] - x[None, :, :]
    length = np.asarray(spec.upper) - np.asarray(spec.lower)
    xij = np.where(np.asarray(spec.periodic), d - length * np.round(d / length), d)
    r2 = np.sum(xij * xij, axis=-1)
    cap = x.shape[0]
    mask = (r2 < (2.0 * h) ** 2) & active[:, None] & active[None, :] & ~np.eye(cap, dtype=bool)
    xij = np.where(mask[..., None], xij, 0.0)
    r = np.sqrt(np.where(mask, r2, 0.0))
    gw = np.asarray(c["kernel"].grad(jnp.asarray(xij), h)) * mask[..., None]
    w = np.asarray(c["kernel"].W(jnp.asarray(r), h)) * mask
    return {"xij": xij, "r": r, "r2": np.where(mask, r2, 0.0), "gW": gw, "W": w, "mask": mask}


def _ref(name, c):
    """Dense NumPy pair sums of section 3.4: per-particle value and the summed magnitude of its pair terms."""
    dp, f, h = _dense_pairs(c), c["f"], c["h"]
    m, rho, p, v, vol = f["m"], f["rho"], f["p"], f["v"], f["V"]
    gw, xij, r2, mask = dp["gW"], dp["xij"], dp["r2"], dp["mask"]
    rs = np.where(rho > 0, rho, 1.0)
    vij = v[:, None, :] - v[None, :, :]
    if name == "continuity":
        t = m[None, :] * np.sum(vij * gw, axis=-1)
    elif name == "pressure":
        t = -(m[None, :] * (p / rs**2)[:, None] + (m * p / rs**2)[None, :])[..., None] * gw
    elif name == "av":
        vx = np.sum(vij * xij, axis=-1)
        rbar = 0.5 * (rs[:, None] + rs[None, :])
        pi = np.where(mask & (vx < 0), -ALPHA * C0 * h * vx / (rbar * (r2 + 0.01 * h * h)), 0.0)
        t = -(m[None, :] * pi)[..., None] * gw
    elif name == "morris":
        coef = m[None, :] * NU * (rs[:, None] + rs[None, :]) / (rs[:, None] * rs[None, :])
        coef = coef * np.sum(xij * gw, axis=-1) / (r2 + ETA**2 * h * h)
        t = coef[..., None] * vij
    elif name == "delta":
        psi = 2.0 * (rs[None, :] - rs[:, None])[..., None] * (-xij) / (r2 + 0.01 * h * h)[..., None]
        t = DELTA * h * C0 * (m / rs)[None, :] * np.sum(psi * gw, axis=-1)
    elif name == "gradient":
        t = (vol[None, :] * (p[:, None] + p[None, :]))[..., None] * gw
    else:
        t = vol[None, :] * np.sum((v[None, :, :] - v[:, None, :]) * gw, axis=-1)
    t = np.where(mask if t.ndim == 2 else mask[..., None], t, 0.0)
    return np.sum(t, axis=1), np.sum(np.abs(t), axis=1)


def _op(name, pg, fj, h):
    """Evaluate the library operator for name with the module-level coefficients."""
    m, rho, p, v, vol = fj["m"], fj["rho"], fj["p"], fj["v"], fj["V"]
    if name == "continuity":
        return continuity_rate(pg, m, v)
    if name == "pressure":
        return pressure_acceleration(pg, m, rho, p)
    if name == "av":
        return artificial_viscosity(pg, m, rho, v, alpha=ALPHA, c0=C0, h=h)
    if name == "morris":
        return morris_viscosity(pg, m, rho, v, nu=NU, eta=ETA, h=h)
    if name == "delta":
        return delta_sph_rate(pg, m, rho, delta=DELTA, c0=C0, h=h)
    if name == "gradient":
        return gradient_sum(pg, vol, p)
    return divergence_difference(pg, vol, v)


OPS = ["continuity", "pressure", "av", "morris", "delta", "gradient", "divergence"]


# --------------------------------------------------------------------------------------------
# hand values on an isolated pair
# --------------------------------------------------------------------------------------------


def _pair(h=1.0, x0=(1.0, 0.0), x1=(0.0, 0.0), dtype=jnp.float64):
    spec = CellListSpec(
        lower=(-1.0, -1.0),
        upper=(3.0, 3.0),
        periodic=(False, False),
        cutoff=2.0,
        max_per_cell=4,
        max_neighbours=3,
        ndim=2,
    )
    x = jnp.asarray([x0, x1], dtype)
    active = jnp.ones(2, bool)
    nl = neighbour_list(_container(x, active), spec)
    return pair_geometry(x, active, nl, spec, WendlandC2(ndim=2), h)


@pytest.mark.slow  # measured 10.1 s on the loaded laptop (amendment 1 ruling applies)
def test_hand_values():
    """Two particles at r = h = 1 with Wendland C2 in 2D (q = 1): W = 21/(64 pi), dW/dr = -35/(32 pi).

    Hand sums of section 3.4 with m = (2, 3), rho = (1, 2), p = (4, 8), v_0 = (-1, 0), v_1 = 0, unit coefficients
    (Monaghan 1992 continuity, pressure and artificial viscosity; Morris, Fox and Zhu 1997; Molteni and Colagrossi
    2009): every term on particle 0 is a multiple of g = 35/(32 pi) along x.
    """
    pg = _pair()
    g = 35.0 / (32.0 * math.pi)
    assert isinstance(pg, PairGeometry)
    assert pg.j.tolist() == [[1, 2, 2], [0, 2, 2]]
    assert pg.mask.tolist() == [[True, False, False], [True, False, False]]
    assert_array_roundoff(pg.W[:, 0], np.full(2, 21.0 / (64.0 * math.pi)), n_ops=8, dtype="float64", label="pair_W")
    assert_array_roundoff(pg.gW[:, 0], np.array([[-g, 0.0], [g, 0.0]]), n_ops=8, dtype="float64", label="pair_gW")
    assert_array_roundoff(pg.r[:, 0], np.ones(2), n_ops=2, dtype="float64", label="pair_r")
    assert_array_roundoff(pg.xij[:, 0], np.array([[1.0, 0.0], [-1.0, 0.0]]), n_ops=1, dtype="float64", label="xij")
    m, rho, p = jnp.asarray([2.0, 3.0]), jnp.asarray([1.0, 2.0]), jnp.asarray([4.0, 8.0])
    v = jnp.asarray([[-1.0, 0.0], [0.0, 0.0]])
    vol = m / rho
    cases = {
        "continuity": (continuity_rate(pg, m, v), np.array([3.0 * g, 2.0 * g])),
        "pressure": (pressure_acceleration(pg, m, rho, p)[:, 0], np.array([18.0 * g, -12.0 * g])),
        "av": (artificial_viscosity(pg, m, rho, v, alpha=1.0, c0=1.0, h=1.0)[:, 0], np.array([3.0, -2.0]) * g / 1.515),
        "morris": (morris_viscosity(pg, m, rho, v, nu=1.0, eta=0.1, h=1.0)[:, 0], np.array([4.5, -3.0]) * g / 1.01),
        "delta": (delta_sph_rate(pg, m, rho, delta=1.0, c0=1.0, h=1.0), np.array([3.0, -4.0]) * g / 1.01),
        "gradient": (gradient_sum(pg, vol, p)[:, 0], np.array([-18.0 * g, 24.0 * g])),
        "divergence": (divergence_difference(pg, vol, v), np.array([-1.5 * g, -2.0 * g])),
    }
    for name, (got, ref) in cases.items():
        assert_array_roundoff(got, ref, n_ops=C_PAIR, dtype="float64", label=f"hand_{name}")
    assert_array_roundoff(pressure_acceleration(pg, m, rho, p)[:, 1], np.zeros(2), n_ops=1, dtype="float64", label="y")


# --------------------------------------------------------------------------------------------
# agreement with dense O(cap^2) sums
# --------------------------------------------------------------------------------------------


def _scatter(c, leaf):
    """Scatter a (cap, k, ...) pair leaf into a dense (cap, cap, ...) array (sentinel column dropped)."""
    pg = c["pg"]
    cap = pg.j.shape[0]
    a = np.asarray(leaf)
    out = np.zeros((cap, cap + 1, *a.shape[2:]), a.dtype)
    rows = np.broadcast_to(np.arange(cap)[:, None], pg.j.shape)
    np.add.at(out, (rows, np.asarray(pg.j)), a)
    return out[:, :cap]


@pytest.mark.parametrize(("d", "periodic"), CLOUDS, ids=CLOUD_IDS)
def test_pair_geometry_matches_dense(d, periodic):
    """pair_geometry gathers exactly the dense pair set (minimum image, r < 2h) with x_ij, r, W and grad_i W_ij.

    Padding slots carry j = cap (the sentinel) and exact zeros in every leaf (contract section 3.4).
    """
    c = _cloud(d, periodic)
    pg, dp = c["pg"], _dense_pairs(c)
    cap = pg.j.shape[0]
    assert np.array_equal(_scatter(c, pg.mask), dp["mask"])
    assert bool(jnp.all(jnp.where(pg.mask, True, pg.j == cap)))
    for leaf in (pg.xij, pg.gW):
        assert bool(jnp.all(jnp.where(pg.mask[..., None], True, leaf == 0)))
    for leaf in (pg.r, pg.W):
        assert bool(jnp.all(jnp.where(pg.mask, True, leaf == 0)))
    n = int(jnp.max(jnp.sum(pg.mask, axis=1)))
    for key in ("xij", "r", "W", "gW"):
        assert_array_roundoff(_scatter(c, getattr(pg, key)), dp[key], n_ops=C_PAIR, dtype="float64", label=f"pg_{key}")
    assert n > 0


@pytest.mark.parametrize("name", OPS)
@pytest.mark.parametrize(("d", "periodic"), CLOUDS, ids=CLOUD_IDS)
def test_operator_matches_dense(name, d, periodic):
    """Each operator equals its section 3.4 pair sum evaluated densely in NumPy (independent of the gather path)."""
    c = _cloud(d, periodic)
    got = np.asarray(_op(name, c["pg"], c["fj"], c["h"]))
    ref, mag = _ref(name, c)
    n = int(jnp.max(jnp.sum(c["pg"].mask, axis=1)))
    assert got.shape == ref.shape
    assert_roundoff(
        float(np.max(np.abs(got - ref))),
        scale=float(np.max(mag)),
        n_ops=C_PAIR + n,
        dtype="float64",
        label=f"dense_{name}_{d}d_{periodic}",
    )


# --------------------------------------------------------------------------------------------
# pair-term symmetry and conservation
# --------------------------------------------------------------------------------------------


def test_pair_term_symmetry():
    """Antisymmetry grad_j W_ji = -grad_i W_ij makes every exchanged pair quantity (anti)symmetric (Monaghan 2005).

    Isolated pair: m_0 a_0 = -m_1 a_1 (pressure, artificial viscosity, Morris), V_0 X_0 = -V_1 X_1 (delta-SPH with
    V = m / rho, gradient_sum), continuity rho_0'/m_1 = rho_1'/m_0 and V_0 D_0 = V_1 D_1 (symmetric pair terms).
    """
    pg = _pair(h=1.0, x0=(0.7, 0.3))
    fj = {
        "m": jnp.asarray([1.3, 0.7]),
        "rho": jnp.asarray([0.95, 1.08]),
        "p": jnp.asarray([2.1, -0.4]),
        "v": jnp.asarray([[-0.8, 0.3], [0.2, -0.5]]),
    }
    fj["V"] = fj["m"] / fj["rho"]
    m, vol = np.asarray(fj["m"]), np.asarray(fj["V"])
    for name in OPS:
        out = np.asarray(_op(name, pg, fj, 1.0))
        if name == "continuity":
            a, b, sign = out[0] / m[1], out[1] / m[0], 1.0
        elif name in ("pressure", "av", "morris"):
            a, b, sign = m[0] * out[0], m[1] * out[1], -1.0
        elif name == "delta":
            w = m / np.asarray(fj["rho"])
            a, b, sign = w[0] * out[0], w[1] * out[1], -1.0
        else:
            a, b, sign = vol[0] * out[0], vol[1] * out[1], 1.0 if name == "divergence" else -1.0
        scale = float(np.max(np.abs(a)))
        assert scale > 0
        assert_roundoff(float(np.max(np.abs(a - sign * b))), scale=scale, n_ops=C_PAIR, dtype="float64", label=name)


MOMENTUM_WEIGHT = {"pressure": "m", "av": "m", "morris": "m", "delta": "m_over_rho", "gradient": "V"}


@pytest.mark.parametrize("name", list(MOMENTUM_WEIGHT))
@pytest.mark.parametrize(("d", "periodic"), CLOUDS, ids=CLOUD_IDS)
def test_linear_momentum(name, d, periodic):
    """Pairwise antisymmetric sums conserve their total (Monaghan 2005; Molteni and Colagrossi 2009).

    sum_i m_i a_i = 0 (pressure, artificial viscosity, symmetric Morris viscosity), sum_i V_i (G p)_i = 0 and
    sum_i V_i D_i = 0 for delta-SPH. Round-off scale: the weighted summed magnitude of the pair terms (section 2.2).
    """
    c = _cloud(d, periodic)
    f = c["f"]
    rs = np.where(f["rho"] > 0, f["rho"], 1.0)
    w = {"m": f["m"], "m_over_rho": f["m"] / rs, "V": f["V"]}[MOMENTUM_WEIGHT[name]]
    w = np.where(c["active"], w, 0.0)
    out = np.asarray(_op(name, c["pg"], c["fj"], c["h"]))
    _, mag = _ref(name, c)
    wb = w if out.ndim == 1 else w[:, None]
    total = np.sum(wb * out, axis=0)
    scale = np.sum(wb * mag, axis=0)
    cap, n = out.shape[0], int(jnp.max(jnp.sum(c["pg"].mask, axis=1)))
    i = int(np.argmax(np.abs(total) / scale)) if out.ndim == 2 else 0
    t, s = np.atleast_1d(total)[i], np.atleast_1d(scale)[i]
    assert_roundoff(float(t), scale=float(s), n_ops=C_PAIR + n + cap, dtype="float64", label=f"mom_{name}_{d}d")


def _angular(c, out, mag):
    x, m = c["x"], np.where(c["active"], c["f"]["m"], 0.0)
    if x.shape[1] == 2:
        lz = m * (x[:, 0] * out[:, 1] - x[:, 1] * out[:, 0])
        total = np.atleast_1d(np.sum(lz))
    else:
        total = np.sum(m[:, None] * np.cross(x, out), axis=0)
    scale = float(np.sum(m * np.linalg.norm(x, axis=1) * np.linalg.norm(mag, axis=1)))
    return float(np.max(np.abs(total))), scale


@pytest.mark.parametrize("name", ["pressure", "av"])
@pytest.mark.parametrize("d", [2, 3])
def test_angular_momentum_central(name, d):
    """Central pair forces (along x_ij) conserve angular momentum: sum_i m_i x_i x a_i = 0 in a bounded box."""
    c = _cloud(d, False)
    out = np.asarray(_op(name, c["pg"], c["fj"], c["h"]))
    defect, scale = _angular(c, out, _ref(name, c)[1])
    cap, n = out.shape[0], int(jnp.max(jnp.sum(c["pg"].mask, axis=1)))
    assert_roundoff(defect, scale=scale, n_ops=C_PAIR + n + cap, dtype="float64", label=f"ang_{name}_{d}d")


def test_morris_negative_controls():
    """Negative controls (section 10 item 3): Morris angular momentum and non-symmetric Morris linear momentum.

    Morris viscosity is along v_ij, so angular momentum is not conserved, and the non-symmetric variant
    2 nu m_j / rho_j breaks linear momentum when densities differ.
    """
    c = _cloud(2, False)
    out = np.asarray(_op("morris", c["pg"], c["fj"], c["h"]))
    defect, scale = _angular(c, out, _ref("morris", c)[1])
    cap, n = out.shape[0], int(jnp.max(jnp.sum(c["pg"].mask, axis=1)))
    with pytest.raises(ToleranceError):
        assert_roundoff(defect, scale=scale, n_ops=C_PAIR + n + cap, dtype="float64", label="ang_morris_neg")
    dp, f, h = _dense_pairs(c), c["f"], c["h"]
    rs = np.where(f["rho"] > 0, f["rho"], 1.0)
    coef = 2.0 * NU * (f["m"] / rs)[None, :] * np.sum(dp["xij"] * dp["gW"], axis=-1) / (dp["r2"] + ETA**2 * h * h)
    t = np.where(dp["mask"][..., None], coef[..., None] * (f["v"][:, None, :] - f["v"][None, :, :]), 0.0)
    m = np.where(c["active"], f["m"], 0.0)
    total = np.sum(m[:, None] * np.sum(t, axis=1), axis=0)
    scale_lin = float(np.max(np.sum(m[:, None] * np.sum(np.abs(t), axis=1), axis=0)))
    with pytest.raises(ToleranceError):
        assert_roundoff(
            float(np.max(np.abs(total))), scale=scale_lin, n_ops=C_PAIR + n + cap, dtype="float64", label="nonsym"
        )


@pytest.mark.parametrize(("d", "periodic"), CLOUDS, ids=CLOUD_IDS)
def test_gradient_divergence_adjoint(d, periodic):
    """Discrete integration by parts: <G p, u>_V = -<p, D u>_V with <a, b>_V = sum_i V_i a_i . b_i.

    Exact for a symmetric neighbour relation and antisymmetric grad W (Cummins and Rudman 1999 projection pair);
    the round-off scale is sum_i V_i (|u_i| . |G p|_i + |p_i| |D u|_i) of the summed pair magnitudes.
    """
    c = _cloud(d, periodic)
    f = c["f"]
    gp = np.asarray(_op("gradient", c["pg"], c["fj"], c["h"]))
    du = np.asarray(_op("divergence", c["pg"], c["fj"], c["h"]))
    mag_g, mag_d = _ref("gradient", c)[1], _ref("divergence", c)[1]
    vol, u, p = f["V"], f["v"], f["p"]
    lhs = np.sum(vol * np.sum(gp * u, axis=1))
    rhs = np.sum(vol * p * du)
    scale = float(np.sum(vol * np.sum(np.abs(u) * mag_g, axis=1)) + np.sum(vol * np.abs(p) * mag_d))
    cap, n = gp.shape[0], int(jnp.max(jnp.sum(c["pg"].mask, axis=1)))
    assert_roundoff(float(lhs + rhs), scale=scale, n_ops=C_PAIR + n + cap, dtype="float64", label=f"adj_{d}d")


def test_inactive_slots_masked():
    """Inactive slots (rho = 0) get exactly zero rates, appear in no row, and leave values and gradients finite."""
    c = _cloud(2, False)
    act = c["active"]
    for name in OPS:
        out = np.asarray(_op(name, c["pg"], c["fj"], c["h"]))
        assert np.all(np.isfinite(out))
        assert np.all(out[~act] == 0)
    assert not bool(jnp.any(c["pg"].mask[~act]))

    def total(rho, p):
        fj = dict(c["fj"], rho=rho, p=p)
        return sum(jnp.sum(_op(name, c["pg"], fj, c["h"])) for name in OPS)

    grads = jax.grad(total, argnums=(0, 1))(c["fj"]["rho"], c["fj"]["p"])
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)


# --------------------------------------------------------------------------------------------
# unit checklist
# --------------------------------------------------------------------------------------------


def test_invalid_config_raises():
    """pair_geometry rejects a kernel whose ndim differs from the cell-list ndim (its normalization would be wrong)."""
    c = _cloud(2, False)
    x = jnp.asarray(c["x"])
    with pytest.raises(ValueError, match="ndim"):
        pair_geometry(x, jnp.asarray(c["active"]), c["nl"], c["spec"], CubicSpline(ndim=3), c["h"])


def test_int_config_accepted():
    """Integer h and integer operator coefficients give the same results as their float values."""
    pg_i, pg_f = _pair(h=1), _pair(h=1.0)
    for key in ("xij", "r", "W", "gW"):
        assert jnp.array_equal(getattr(pg_i, key), getattr(pg_f, key))
    m, rho, v = jnp.asarray([2.0, 3.0]), jnp.asarray([1.0, 2.0]), jnp.asarray([[-1.0, 0.0], [0.0, 0.0]])
    pairs = [
        (
            artificial_viscosity(pg_f, m, rho, v, alpha=1, c0=2, h=1),
            artificial_viscosity(pg_f, m, rho, v, alpha=1.0, c0=2.0, h=1.0),
        ),
        (
            morris_viscosity(pg_f, m, rho, v, nu=1, eta=1, h=1),
            morris_viscosity(pg_f, m, rho, v, nu=1.0, eta=1.0, h=1.0),
        ),
        (delta_sph_rate(pg_f, m, rho, delta=1, c0=2, h=1), delta_sph_rate(pg_f, m, rho, delta=1.0, c0=2.0, h=1.0)),
    ]
    for a, b in pairs:
        assert jnp.array_equal(a, b)


@pytest.mark.parametrize(
    "dtype",
    [pytest.param(jnp.float32, marks=pytest.mark.slow), jnp.float64],  # float32 measured 10.6 s on the loaded laptop
    ids=["float32", "float64"],
)
def test_shape_dtype_jit_vmap(dtype):
    """pair_geometry and every operator keep shapes and dtype (float32 stays float32); jit, vmap and eager agree."""
    c = _cloud(2, True)
    tag = str(np.dtype(dtype))
    x, act = jnp.asarray(c["x"], dtype), jnp.asarray(c["active"])
    pg = pair_geometry(x, act, c["nl"], c["spec"], c["kernel"], c["h"])
    cap, k = c["nl"].idx.shape
    assert pg.xij.shape == (cap, k, 2)
    assert pg.gW.dtype == dtype
    assert pg.W.dtype == dtype
    assert pg.r.dtype == dtype
    pgj = eqx.filter_jit(pair_geometry)(x, act, c["nl"], c["spec"], c["kernel"], c["h"])
    assert_array_roundoff(pgj.gW, pg.gW, n_ops=C_PAIR, dtype=tag, label=f"pg_jit_{tag}")
    fj = {key: jnp.asarray(val, dtype) for key, val in c["f"].items()}
    for name in OPS:
        eager = _op(name, pg, fj, c["h"])
        jitted = jax.jit(lambda pg_, fj_, name=name: _op(name, pg_, fj_, c["h"]))(pg, fj)
        vfj = dict(fj, v=jnp.stack([fj["v"], 2.0 * fj["v"]]), p=jnp.stack([fj["p"], fj["p"]]))
        vm = jax.vmap(lambda v_, p_, name=name: _op(name, pg, dict(fj, v=v_, p=p_), c["h"]))(vfj["v"], vfj["p"])
        assert eager.shape == ((cap,) if name in ("continuity", "delta", "divergence") else (cap, 2))
        assert eager.dtype == dtype
        assert jitted.dtype == dtype
        assert vm.dtype == dtype
        assert vm.shape == (2, *eager.shape)
        n = C_PAIR + k
        assert_array_roundoff(jitted, eager, n_ops=n, dtype=tag, label=f"{name}_jit_{tag}")
        assert_array_roundoff(vm[0], eager, n_ops=n, dtype=tag, label=f"{name}_vmap_{tag}")


def _small():
    """Bounded 4 x 4 cloud, all active, compressive velocity v = -(x - centre) so v_ij . x_ij < 0 on every pair."""
    c = _cloud(2, False, n_side=4, n_inactive=0)
    centre = np.full(2, 0.5)
    fj = dict(c["fj"], v=jnp.asarray(-(c["x"] - centre)))
    return c, fj


@pytest.mark.parametrize(
    "name",
    [pytest.param("continuity", marks=pytest.mark.slow), *OPS[1:]],  # continuity measured 14.0 s, loaded laptop
)
def test_check_grads(name):
    """Operators are smooth away from kernel breakpoints and the viscosity switch: fwd and rev pass check_grads.

    Differentiated in the positions (through pair_geometry) and in v, rho and p.
    """
    c, fj = _small()
    act = jnp.asarray(c["active"])

    def of_x(x):
        pg = pair_geometry(jnp.asarray(x), act, c["nl"], c["spec"], c["kernel"], c["h"])
        return _op(name, pg, fj, c["h"])

    def of_fields(v, rho, p):
        v, rho, p = jnp.asarray(v), jnp.asarray(rho), jnp.asarray(p)
        return _op(name, c["pg"], dict(fj, v=v, rho=rho, p=p, V=fj["m"] / rho), c["h"])

    check_grads(of_x, (jnp.asarray(c["x"]),), order=1, modes=("fwd", "rev"))
    check_grads(of_fields, (fj["v"], fj["rho"], fj["p"]), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    c = _cloud(2, True)
    act = jnp.asarray(c["active"])

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(x, p):
        pg = pair_geometry(x, act, c["nl"], c["spec"], c["kernel"], c["h"])
        return pressure_acceleration(pg, c["fj"]["m"], c["fj"]["rho"], p)

    jr = jax.jit(run)
    x = jnp.asarray(c["x"])
    jr(x, c["fj"]["p"])
    jr(x + 1e-3, 2.0 * c["fj"]["p"])
