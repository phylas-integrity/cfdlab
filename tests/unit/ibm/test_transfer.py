"""cfdlab.ibm.transfer: interpolation J and spreading S of the immersed-boundary method (P05-C13, transfer part).

Laws (Peskin 2002, doi:10.1017/S0962492902000077; Roma, Peskin and Berger 1999, doi:10.1006/jcph.1999.6293):
adjointness <J u, F>_markers = <u, S F>_W, total force and torque conservation of S, translation invariance
(whole-cell shifts and the sub-cell invariance of J S from sum phi^2), agreement with a dense brute-force
transcription including periodic wrap, and the D4 checklist (shapes, inactive markers, vmap, jit, check_grads
in values and positions, float32, retracing, invalid configuration).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.field import make_field
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.kernels import Peskin4, Roma3
from cfdlab.ibm.transfer import LagrangianBody, circle_body, interpolate, spread
from cfdlab.particles.container import add_particles, empty_container
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

# jitted wrappers for the identity tests (one compilation per location and shape instead of eager dispatch)
interpolate_jit = eqx.filter_jit(interpolate)
spread_jit = eqx.filter_jit(spread)

KERNELS = {"peskin4": Peskin4(), "roma3": Roma3()}
SQUARE = {"peskin4": 3.0 / 8.0, "roma3": 1.0 / 2.0}  # sum_j phi(r - j)^2 (kernel definitions)
LOCATIONS = ("cell", "face0", "face1")  # node layout is covered by the dense transcription test
F64 = jnp.float64


def _grid(n=32, periodic=(True, True)):
    return StaggeredGrid(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=periodic, halo=1)


def _body(positions, weights, active=None, capacity=None, dtype=F64):
    """LagrangianBody with the given marker positions and weights (Delta V_k) in the first slots."""
    positions = jnp.asarray(positions, dtype)
    m = positions.shape[0]
    cap = m if capacity is None else capacity
    mask = jnp.ones((m,), bool) if active is None else jnp.asarray(active)
    c = add_particles(
        empty_container(cap, 2, dtype), positions, jnp.zeros_like(positions), jnp.asarray(weights, dtype), mask
    )
    w = jnp.where(c.active, c.volumes, 0.0)
    return LagrangianBody(markers=c, weights=w, velocity=jnp.zeros((cap, 2), dtype))


def _random_body(seed, m=50, lo=0.3, hi=0.7, dtype=F64):
    k1, k2 = jax.random.split(jax.random.key(seed))
    pos = lo + (hi - lo) * jax.random.uniform(k1, (m, 2), dtype)
    w = (1.0 / 32) ** 2 * (0.5 + jax.random.uniform(k2, (m,), dtype))
    return _body(pos, w, dtype=dtype)


def _field(g, loc, data):
    return make_field(jnp.asarray(data)[..., None], g, loc, ("u",))


def _random_field(g, loc, seed, dtype=F64):
    shape = g.measure(loc).shape
    return _field(g, loc, jax.random.normal(jax.random.key(seed), shape, dtype))


def _dense_delta(g, loc, body, kernel):
    """Dense matrix Phi[k, x] = prod_d phi((x_d - X_kd) / h_d), minimal image on periodic axes (NumPy)."""
    x = np.asarray(g.coordinates(loc)).reshape(-1, 2)
    xk = np.asarray(body.markers.positions)
    out = np.ones((xk.shape[0], x.shape[0]))
    for d in range(2):
        diff = x[None, :, d] - xk[:, None, d]
        if g.periodic[d]:
            length = g.upper[d] - g.lower[d]
            diff = diff - length * np.round(diff / length)
        out = out * np.asarray(kernel.phi(jnp.asarray(diff / g.spacing[d])))
    return out * np.asarray(body.markers.active)[:, None]


@pytest.mark.parametrize("periodic", [True, False], ids=["periodic", "walls"])
@pytest.mark.parametrize("name", list(KERNELS))
def test_spread_is_interpolate_transpose(name, periodic):
    """Adjointness <J u, F>_markers = <u, S F>_W (Peskin 2002, section 6): 50 markers in [0.3, 0.7]^2, n = 32."""
    kernel = KERNELS[name]
    g = _grid(32, (periodic, periodic))
    body = _random_body(0)
    F = jax.random.normal(jax.random.key(1), (50,), F64)
    hprod = math.prod(g.spacing)
    dv = np.asarray(body.weights)
    for loc in LOCATIONS:
        u = _random_field(g, loc, 0)
        ju = np.asarray(interpolate_jit(u, body, kernel))
        sf = np.asarray(spread_jit(F, body, kernel, g, loc).data[..., 0])
        lhs = float(np.sum(dv * ju * np.asarray(F)))
        rhs = float(np.sum(hprod * np.asarray(u.data[..., 0]) * sf))
        phi = _dense_delta(g, loc, body, kernel)
        scale = float(
            np.sum(
                dv[:, None] * np.abs(np.asarray(F))[:, None] * phi * np.abs(np.asarray(u.data[..., 0])).reshape(1, -1)
            )
        )
        n_ops = kernel.support**2 + 50
        assert_roundoff(abs(lhs - rhs), scale=scale, n_ops=n_ops, dtype=F64, label=f"adjoint_{name}_{periodic}_{loc}")


@pytest.mark.parametrize("name", list(KERNELS))
def test_materialized_spread_is_weighted_transpose(name):
    """S = W_grid^{-1} J^T W_markers for the materialized matrices (jacfwd of the linear maps)."""
    kernel = KERNELS[name]
    g = _grid(16, (True, False))
    body = _random_body(3, m=12)
    loc = "face1"
    shape = g.measure(loc).shape
    J = jax.jacfwd(lambda d: interpolate_jit(_field(g, loc, d), body, kernel))(jnp.zeros(shape, F64)).reshape(12, -1)
    S = jax.jacfwd(lambda v: spread_jit(v, body, kernel, g, loc).data[..., 0])(jnp.zeros((12,), F64)).reshape(-1, 12)
    expected = np.asarray(J).T * np.asarray(body.weights)[None, :] / math.prod(g.spacing)
    assert_array_roundoff(S, expected, n_ops=4, dtype=F64, label=f"S_matrix_{name}")


@pytest.mark.parametrize("periodic", [True, False], ids=["periodic", "walls"])
@pytest.mark.parametrize("name", list(KERNELS))
def test_matches_dense_transcription(name, periodic):
    """J and S equal the dense delta_h sums of the contract formulas, including periodic wrap near x = 0."""
    kernel = KERNELS[name]
    g = _grid(16, (periodic, periodic))
    lo = 0.005 if periodic else 0.2
    body = _random_body(5, m=20, lo=lo, hi=1.0 - lo)
    F = jax.random.normal(jax.random.key(6), (20,), F64)
    for loc in ("face0", "node"):
        u = _random_field(g, loc, 7)
        phi = _dense_delta(g, loc, body, kernel)
        ju_ref = phi @ np.asarray(u.data[..., 0]).reshape(-1)
        sf_ref = (phi.T @ (np.asarray(F) * np.asarray(body.weights))) / math.prod(g.spacing)
        assert_array_roundoff(
            interpolate_jit(u, body, kernel), ju_ref, n_ops=kernel.support**2, dtype=F64, label="J_dense"
        )
        sf = spread_jit(F, body, kernel, g, loc).data[..., 0].reshape(-1)
        assert_array_roundoff(sf, sf_ref, n_ops=20 * kernel.support**2, dtype=F64, label="S_dense")


def _spread_xy(body, kernel, g, F):
    """Spread a marker force (F_x, F_y) to the MAC faces: f_x on face0, f_y on face1."""
    fx = spread_jit(F[:, 0], body, kernel, g, "face0").data[..., 0]
    fy = spread_jit(F[:, 1], body, kernel, g, "face1").data[..., 0]
    return fx, fy


@pytest.mark.parametrize("name", list(KERNELS))
def test_force_conservation(name):
    """Total force: sum_x S F prod(h) = sum_k F_k Delta V_k (partition of unity sum_j phi(r - j) = 1)."""
    kernel = KERNELS[name]
    g = _grid(32)
    body = _random_body(11)
    F = jax.random.normal(jax.random.key(12), (50, 2), F64)
    fx, fy = _spread_xy(body, kernel, g, F)
    hprod = math.prod(g.spacing)
    dv = np.asarray(body.weights)
    for c, f in enumerate((fx, fy)):
        grid_total = hprod * float(jnp.sum(f))
        marker_total = float(np.sum(np.asarray(F[:, c]) * dv))
        scale = float(np.sum(np.abs(np.asarray(F[:, c])) * dv))
        assert_roundoff(
            abs(grid_total - marker_total),
            scale=scale,
            n_ops=g.shape[0] * g.shape[1] + 50,
            dtype=F64,
            label=f"force_{name}_{c}",
        )


@pytest.mark.parametrize("name", list(KERNELS))
def test_torque_conservation(name):
    """Total torque: sum_x (x f_y - y f_x) prod(h) = sum_k (X F_y - Y F_x) Delta V_k (first moment of phi is 0)."""
    kernel = KERNELS[name]
    g = _grid(32)
    body = _random_body(13)
    F = jax.random.normal(jax.random.key(14), (50, 2), F64)
    fx, fy = _spread_xy(body, kernel, g, F)
    hprod = math.prod(g.spacing)
    y0 = g.coordinates("face0")[..., 1]
    x1 = g.coordinates("face1")[..., 0]
    grid_torque = hprod * float(jnp.sum(x1 * fy) - jnp.sum(y0 * fx))
    X = np.asarray(body.markers.positions)
    dv = np.asarray(body.weights)
    Fn = np.asarray(F)
    marker_torque = float(np.sum((X[:, 0] * Fn[:, 1] - X[:, 1] * Fn[:, 0]) * dv))
    scale = float(np.sum((np.abs(X[:, 0] * Fn[:, 1]) + np.abs(X[:, 1] * Fn[:, 0])) * dv))
    n_ops = g.shape[0] * g.shape[1] + 50
    assert_roundoff(abs(grid_torque - marker_torque), scale=scale, n_ops=n_ops, dtype=F64, label=f"torque_{name}")


@pytest.mark.parametrize("name", list(KERNELS))
def test_translation_invariance(name):
    """Whole-cell shift: markers moved by 3 cells along x spread to the rolled field (periodic grid)."""
    kernel = KERNELS[name]
    g = _grid(32)
    body = _random_body(15)
    shifted = _body(body.markers.positions + jnp.array([3 * g.spacing[0], 0.0]), body.weights)
    F = 10.0 * jax.random.normal(jax.random.key(16), (50,), F64)
    for loc in LOCATIONS:
        f = spread_jit(F, body, kernel, g, loc).data[..., 0]
        fs = spread_jit(F, shifted, kernel, g, loc).data[..., 0]
        assert_array_roundoff(
            fs, jnp.roll(f, 3, axis=0), n_ops=kernel.support**2 + 50, dtype=F64, label=f"shift_{name}_{loc}"
        )


@pytest.mark.parametrize("name", list(KERNELS))
def test_single_marker_js_independent_of_offset(name):
    """Sub-cell invariance: J S F = F Delta V (sum phi^2)^2 / prod(h) for one marker at any offset."""
    kernel = KERNELS[name]
    g = _grid(16)
    hprod = math.prod(g.spacing)
    offsets = np.linspace(0.0, 1.0, 7, endpoint=False)
    for ox in offsets:
        for oy in (0.13, 0.5, 0.91):
            pos = jnp.array([[0.5 + ox / 16, 0.5 + oy / 16]])
            body = _body(pos, jnp.array([hprod]))
            for loc in ("cell", "face0"):
                f = spread_jit(jnp.array([2.0]), body, kernel, g, loc)
                js = float(interpolate_jit(f, body, kernel)[0])
                expected = 2.0 * SQUARE[name] ** 2
                assert_roundoff(
                    abs(js - expected), scale=2.0, n_ops=2 * kernel.support**2, dtype=F64, label=f"JS_{name}"
                )


def test_circle_body_hand_values():
    """circle_body: n = ceil(2 pi r / h) markers on the circle, Delta V = (2 pi r / n) h, prescribed velocity 0."""
    h, r = 1.0 / 32, 0.1
    body = circle_body((0.5, 0.4), r, h, 40, F64)
    n = math.ceil(2 * math.pi * r / h)
    act = np.asarray(body.markers.active)
    assert int(act.sum()) == n
    assert not act[n:].any()
    X = np.asarray(body.markers.positions)[:n]
    radius = np.hypot(X[:, 0] - 0.5, X[:, 1] - 0.4)
    assert_array_roundoff(radius, np.full(n, r), n_ops=4, dtype=F64, label="circle_radius")
    w = np.asarray(body.weights)
    assert_roundoff(
        abs(float(w.sum()) - 2 * math.pi * r * h), scale=2 * math.pi * r * h, n_ops=n, dtype=F64, label="circle_area"
    )
    assert float(np.max(np.abs(w[n:]))) == 0.0
    assert body.velocity.shape == (40, 2)
    assert float(jnp.max(jnp.abs(body.velocity))) == 0.0
    assert body.weights.dtype == F64
    assert body.markers.positions.dtype == F64


def test_inactive_markers_contribute_zero():
    """Inactive slots interpolate to 0 and spread nothing: the result equals the body without those markers."""
    kernel = Peskin4()
    g = _grid(16)
    full = _random_body(21, m=10)
    active = jnp.arange(10) % 3 != 0
    part = eqx.tree_at(lambda b: b.markers.active, full, active)  # same slots, some switched off
    kept = _body(full.markers.positions[np.asarray(active)], full.weights[np.asarray(active)], capacity=10)
    u = _random_field(g, "cell", 22)
    ju = interpolate(u, part, kernel)
    assert ju.shape == (10,)
    assert float(jnp.max(jnp.abs(ju[~part.markers.active]))) == 0.0
    vals = jnp.arange(1.0, 11.0)
    a = spread(vals, part, kernel, g, "cell").data
    kept_vals = jnp.concatenate([vals[np.asarray(active)], jnp.zeros(10 - int(active.sum()))])
    b = spread(kept_vals, kept, kernel, g, "cell").data
    assert_array_roundoff(a, b, n_ops=kernel.support**2 + 10, dtype=F64, label="inactive_spread")


def _shape_setup():
    g = _grid(16, (True, False))
    return Roma3(), g, _random_body(31, m=8), _random_field(g, "face0", 32)


def test_shapes_and_jit_matches_eager():
    """Shape contract (cap,) for J and the point shape for S; jit and eager agree to round-off."""
    kernel, g, body, u = _shape_setup()
    eager = interpolate(u, body, kernel)
    assert eager.shape == (8,)
    assert_array_roundoff(interpolate_jit(u, body, kernel), eager, n_ops=kernel.support**2, dtype=F64, label="jit_J")
    vals = jnp.linspace(-1.0, 1.0, 8)
    s_eager = spread(vals, body, kernel, g, "face0").data
    assert s_eager.shape == (*g.measure("face0").shape, 1)
    s_jit = spread_jit(vals, body, kernel, g, "face0").data
    assert_array_roundoff(s_jit, s_eager, n_ops=8 * kernel.support**2, dtype=F64, label="jit_S")


def test_vmap_matches_loop():
    """Batching over marker values (S) and over fields (J) with jax.vmap equals the per-item loop."""
    kernel, g, body, _ = _shape_setup()
    vals = jax.random.normal(jax.random.key(33), (3, 8), F64)
    batched = jax.vmap(lambda v: spread(v, body, kernel, g, "face0").data)(vals)
    assert batched.shape == (3, *g.measure("face0").shape, 1)
    datas = jax.random.normal(jax.random.key(34), (3, *g.measure("face0").shape), F64)
    bi = jax.vmap(lambda d: interpolate(_field(g, "face0", d), body, kernel))(datas)
    assert bi.shape == (3, 8)
    for k in range(3):
        ref = spread_jit(vals[k], body, kernel, g, "face0").data
        assert_array_roundoff(batched[k], ref, n_ops=8 * kernel.support**2, dtype=F64, label="vmap_S")
        ref_j = interpolate_jit(_field(g, "face0", datas[k]), body, kernel)
        assert_array_roundoff(bi[k], ref_j, n_ops=kernel.support**2, dtype=F64, label="vmap_J")


def test_float32_preserved():
    """float32 fields, markers and values give float32 results (dtype-generic code)."""
    kernel, g, _, _ = _shape_setup()
    body32 = _random_body(31, m=8, dtype=jnp.float32)
    u32 = _random_field(g, "face0", 32, jnp.float32)
    assert interpolate_jit(u32, body32, kernel).dtype == jnp.float32
    assert spread_jit(jnp.ones(8, jnp.float32), body32, kernel, g, "face0").data.dtype == jnp.float32


def test_check_grads_values_and_positions():
    """J and S are linear in values and C1 in marker positions: fwd and rev derivatives (kernels are C1)."""
    kernel = Peskin4()
    g = _grid(16)
    body = _random_body(41, m=6)
    u = _random_field(g, "cell", 42)
    vals = jax.random.normal(jax.random.key(43), (6,), F64)

    def interp_pos(x):
        b = eqx.tree_at(lambda bb: bb.markers.positions, body, jnp.asarray(x))
        return interpolate(u, b, kernel)

    def spread_pos(x):
        b = eqx.tree_at(lambda bb: bb.markers.positions, body, jnp.asarray(x))
        return spread(vals, b, kernel, g, "cell").data

    check_grads(
        lambda d: interpolate(_field(g, "cell", jnp.asarray(d)), body, kernel),
        (u.data[..., 0],),
        order=1,
        modes=["fwd", "rev"],
    )
    check_grads(lambda v: spread(jnp.asarray(v), body, kernel, g, "cell").data, (vals,), order=1, modes=["fwd", "rev"])
    check_grads(interp_pos, (body.markers.positions,), order=1, modes=["fwd", "rev"], eps=1e-6)
    check_grads(spread_pos, (body.markers.positions,), order=1, modes=["fwd", "rev"], eps=1e-6)


def test_no_retracing():
    """Repeated jitted calls with the same shapes trace once."""
    kernel = Peskin4()
    g = _grid(16)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def both(u, body, vals):
        return interpolate(u, body, kernel), spread(vals, body, kernel, g, "cell").data

    for k in range(3):
        both(_random_field(g, "cell", 50 + k), _random_body(60 + k, m=5), jnp.ones(5) * k)


def test_wall_crossing_stencil_raises():
    """On a wall axis a marker whose stencil leaves the grid is a runtime error (eqx.error_if)."""
    g = _grid(16, (False, False))
    body = _body(jnp.array([[0.03, 0.5]]), jnp.array([1e-3]))
    u = _random_field(g, "cell", 70)
    with pytest.raises(eqx.EquinoxRuntimeError, match="crosses a wall"):
        jax.block_until_ready(interpolate(u, body, Peskin4()))
    with pytest.raises(eqx.EquinoxRuntimeError, match="crosses a wall"):
        jax.block_until_ready(spread(jnp.ones(1), body, Peskin4(), g, "cell").data)


def test_circle_body_retraction_hand_values():
    """circle_body with retraction r_d: markers on the circle of radius r - r_d (Breugem 2012 inward retraction).

    Hand values: n = ceil(2 pi (r - r_d) / h) markers at distance r - r_d from the centre, total weight
    2 pi (r - r_d) h; retraction 0 reproduces the unretracted body exactly.
    """
    h, r, rd = 1.0 / 32, 0.1, 0.4 / 32
    body = circle_body((0.5, 0.4), r, h, 40, F64, retraction=rd)
    rr = r - rd
    n = math.ceil(2 * math.pi * rr / h)
    act = np.asarray(body.markers.active)
    assert int(act.sum()) == n
    X = np.asarray(body.markers.positions)[:n]
    radius = np.hypot(X[:, 0] - 0.5, X[:, 1] - 0.4)
    assert_array_roundoff(radius, np.full(n, rr), n_ops=4, dtype=F64, label="circle_retracted_radius")
    w = float(np.asarray(body.weights).sum())
    assert_roundoff(abs(w - 2 * math.pi * rr * h), scale=2 * math.pi * rr * h, n_ops=n, dtype=F64, label="ret_area")
    plain = circle_body((0.5, 0.4), r, h, 40, F64)
    zero = circle_body((0.5, 0.4), r, h, 40, F64, retraction=0.0)
    assert np.array_equal(np.asarray(plain.markers.positions), np.asarray(zero.markers.positions))


def _bad(rule):
    g = _grid(16)
    body = _random_body(80, m=4)
    if rule == "radius":
        return lambda: circle_body((0.5, 0.5), 0.0, 1.0 / 32, 40, F64)
    if rule == "capacity":
        return lambda: circle_body((0.5, 0.5), 0.1, 1.0 / 32, 10, F64)
    if rule == "retraction":
        return lambda: circle_body((0.5, 0.5), 0.1, 1.0 / 32, 40, F64, retraction=0.1)
    if rule == "weights_shape":
        return lambda: LagrangianBody(markers=body.markers, weights=jnp.ones(3), velocity=jnp.zeros((3, 2)))
    if rule == "velocity_shape":
        return lambda: LagrangianBody(markers=body.markers, weights=body.weights, velocity=jnp.zeros((4, 3)))
    if rule == "ncomp":
        u2 = make_field(jnp.zeros((16, 16, 2)), g, "cell", ("a", "b"))
        return lambda: interpolate(u2, body, Peskin4())
    if rule == "location":
        return lambda: spread(jnp.ones(4), body, Peskin4(), g, "face2")
    g3 = StaggeredGrid(shape=(4, 4, 4), lower=(0.0,) * 3, upper=(1.0,) * 3, periodic=(True,) * 3, halo=1)
    return lambda: spread(jnp.ones(4), body, Peskin4(), g3, "cell")


MATCH = {
    "radius": "radius",
    "capacity": "capacity",
    "retraction": "retraction",
    "weights_shape": "weights",
    "velocity_shape": "velocity",
    "ncomp": "one component",
    "location": "location",
    "ndim": "ndim",
}


@pytest.mark.parametrize("rule", list(MATCH))
def test_invalid_config_raises(rule):
    """Section 2.2 rules: radius <= 0, capacity < n_markers, retraction outside [0, r), shapes, scalar fields, ndim."""
    with pytest.raises(ValueError, match=MATCH[rule]):
        _bad(rule)()
