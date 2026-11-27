"""cfdlab.lbm.boundaries: halfway bounce-back, moving walls and Zou-He faces (unit checklist, contract section 9).

Sections: incoming sets by velocity on every lattice, axis and side; the bounce-back mask (exactly the boundary layer
times the incoming set changes) and its at-rest value ``f*_{opposite}`` bitwise; the Ladd moving-wall term by hand;
Zou-He velocity and pressure faces by hand and by their imposed moments; then the unit checklist (invalid config,
int config, shape/dtype/jit/vmap, check_grads, retracing).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.lbm.boundaries import HalfwayBounceBack, ZouHePressure, ZouHeVelocity
from cfdlab.lbm.lattices import d2q9, d3q19, lattice
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

NAMES = ["d2q9", "d3q19", "d3q27"]
N_INCOMING = {"d2q9": 3, "d3q19": 5, "d3q27": 9}
DIM = {"d2q9": 2, "d3q19": 3, "d3q27": 3}
CASES = [(n, a, s) for n in NAMES for a in range(DIM[n]) for s in (0, 1)]
CASE_IDS = [f"{n}-axis{a}-side{s}" for n, a, s in CASES]


def _shape(lat):
    return (5, 4) if lat.d == 2 else (4, 3, 3)


def _pops(lat, seed, dtype=jnp.float64):
    """Return populations w (1 + 0.1 N(0,1)) on the test grid (positive, near equilibrium at rest)."""
    rng = np.random.default_rng(seed)
    w = np.asarray([float(x) for x in lat.weights_exact])
    f = w * (1.0 + 0.1 * rng.standard_normal((*_shape(lat), lat.q)))
    return jnp.asarray(f, dtype=dtype)


def _velocity(d):
    return (0.05, -0.03, 0.02)[:d]


def _layer(a, axis, side):
    """Boundary layer ``i_axis = 0`` (side 0) or ``n_axis - 1`` (side 1) of a ``(*grid, q)`` array."""
    a = np.asarray(a)
    return np.take(a, 0 if side == 0 else a.shape[axis] - 1, axis=axis)


def _boundaries(lat, axis, side):
    u = _velocity(lat.d)
    return {
        "bounce_back": HalfwayBounceBack(axis=axis, side=side),
        "moving_wall": HalfwayBounceBack(
            axis=axis, side=side, wall_velocity=tuple(0.0 if k == axis else v for k, v in enumerate(u)), rho_wall=1.1
        ),
        "zou_he_velocity": ZouHeVelocity(axis=axis, side=side, velocity=u),
        "zou_he_pressure": ZouHePressure(axis=axis, side=side, rho=1.02),
    }


# --------------------------------------------------------------------------------------------
# incoming sets and masks
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "axis", "side"), CASES, ids=CASE_IDS)
def test_incoming_sets(name, axis, side):
    """Incoming populations of a face are those with s c_{i,axis} > 0, s = +1 (side 0) or -1 (side 1), by velocity.

    Their count is the number of velocities with one fixed nonzero component: 3 (D2Q9), 5 (D3Q19), 9 (D3Q27).
    """
    lat = lattice(name)
    s = 1 if side == 0 else -1
    expected = tuple(lat.index(v) for v in lat.velocities if s * v[axis] > 0)
    for b in _boundaries(lat, axis, side).values():
        inc = b.incoming(lat)
        assert inc == expected
        assert len(inc) == N_INCOMING[name]
        assert all(s * lat.velocities[i][axis] == 1 for i in inc)
        outgoing = {lat.opposite[i] for i in inc}
        assert outgoing == {i for i, v in enumerate(lat.velocities) if s * v[axis] < 0}
        assert b.conserves_momentum() is False


@pytest.mark.parametrize(("name", "axis", "side"), CASES, ids=CASE_IDS)
def test_bounce_back_mask_and_rest_value(name, axis, side):
    """Halfway bounce-back at rest (Ladd 1994): f_i <- f*_{opposite(i)} on the layer for incoming i, bitwise.

    Every other population (other nodes, and non-incoming populations on the layer) is bitwise unchanged, so the
    changed set is exactly the static mask (boundary layer) x (incoming set).
    """
    lat = lattice(name)
    f_post, f_str = _pops(lat, 0), _pops(lat, 1)
    b = HalfwayBounceBack(axis=axis, side=side)
    g = np.asarray(b.apply(lat, f_post, f_str, 0.0, {}))
    changed = g != np.asarray(f_str)
    mask = np.zeros(changed.shape, dtype=bool)
    idx: list[slice | int] = [slice(None)] * lat.d
    idx[axis] = 0 if side == 0 else changed.shape[axis] - 1
    for i in b.incoming(lat):
        mask[(*idx, i)] = True
    assert np.array_equal(changed, mask)
    layer_new, layer_post = _layer(g, axis, side), _layer(f_post, axis, side)
    for i in b.incoming(lat):
        assert np.array_equal(layer_new[..., i], layer_post[..., lat.opposite[i]])


def test_moving_wall_hand_value():
    """Ladd 1994 moving-wall term 2 w_i rho_wall (c_i . u_w) / c_s^2, by hand on a D2Q9 lower wall (axis 1).

    With u_w = (0.1, 0) and rho_wall = 1: c = (0, 1) gets 0, c = (1, 1) gets 2 (1/36) 0.1 3 = 1/60 and c = (-1, 1)
    gets -1/60, so the incoming mass is unchanged (the tangential terms cancel).
    """
    lat = d2q9()
    f_post, f_str = _pops(lat, 0), _pops(lat, 1)
    b = HalfwayBounceBack(axis=1, side=0, wall_velocity=(0.1, 0.0), rho_wall=1.0)
    g = _layer(b.apply(lat, f_post, f_str, 0.0, {}), 1, 0)
    post = _layer(f_post, 1, 0)
    hand = {(0, 1): 0.0, (1, 1): 1.0 / 60.0, (-1, 1): -1.0 / 60.0}
    for v, term in hand.items():
        i = lat.index(v)
        ref = post[..., lat.opposite[i]] + term
        assert_array_roundoff(g[..., i], ref, n_ops=8, dtype="float64", label=f"moving_wall_{v}")
    inc = list(b.incoming(lat))
    mass_new = np.sum(g[..., inc], axis=-1)
    mass_bb = np.sum(post[..., [lat.opposite[i] for i in inc]], axis=-1)
    assert_array_roundoff(mass_new, mass_bb, n_ops=8, dtype="float64", label="moving_wall_mass")


# --------------------------------------------------------------------------------------------
# Zou-He faces
# --------------------------------------------------------------------------------------------


def test_zou_he_velocity_hand_value():
    """Zou and He 1997 west velocity inlet on D2Q9 at the rest equilibrium f = w, u = (0.05, 0), by hand.

    sum_P f + 2 sum_O f = 6/9 + 2 (1/9 + 2/36) = 1, so rho = 1 / (1 - 0.05); f_(1,0) = 1/9 + (2/3) rho 0.05 and
    f_(1,+-1) = 1/36 + (1/6) rho 0.05 (the tangential correction vanishes by symmetry).
    """
    lat = d2q9()
    w = lat.w(jnp.float64)
    f = jnp.broadcast_to(w, (4, 3, 9))
    b = ZouHeVelocity(axis=0, side=0, velocity=(0.05, 0.0))
    g = np.asarray(b.apply(lat, f, f, 0, {}))[0]
    rho = 1.0 / 0.95
    hand = {(1, 0): 1.0 / 9.0 + (2.0 / 3.0) * rho * 0.05, (1, 1): 1.0 / 36.0 + rho * 0.05 / 6.0}
    hand[(1, -1)] = hand[(1, 1)]
    for v, ref in hand.items():
        assert_array_roundoff(g[:, lat.index(v)], np.full(3, ref), n_ops=36, dtype="float64", label=f"zh_hand_{v}")
    assert np.array_equal(np.asarray(g[:, lat.index((0, 0))]), np.full(3, float(w[0])))


@pytest.mark.parametrize("kind", ["velocity", "pressure"])
@pytest.mark.parametrize(("name", "axis", "side"), CASES, ids=CASE_IDS)
def test_zou_he_moments_and_untouched(name, axis, side, kind):
    """Zou-He faces impose sum f = rho and sum f c = rho u at round-off (Zou and He 1997; Hecht and Harting 2010).

    Populations outside the layer x incoming set are bitwise unchanged.

    Velocity kind: rho is the boundary's own density; pressure kind: rho = 1.02 and the tangential velocity is 0.
    """
    lat = lattice(name)
    f_str = _pops(lat, 2)
    if kind == "velocity":
        b = ZouHeVelocity(axis=axis, side=side, velocity=_velocity(lat.d))
    else:
        b = ZouHePressure(axis=axis, side=side, rho=1.02)
    g = np.asarray(b.apply(lat, _pops(lat, 3), f_str, 0.0, {}))
    keep = np.ones(g.shape, dtype=bool)
    idx: list[slice | int] = [slice(None)] * lat.d
    idx[axis] = 0 if side == 0 else g.shape[axis] - 1
    for i in b.incoming(lat):
        keep[(*idx, i)] = False
    assert np.array_equal(g[keep], np.asarray(f_str)[keep])
    layer = _layer(g, axis, side).reshape(-1, lat.q)
    c = np.asarray(lat.velocities, dtype=np.float64)
    rho = np.sum(layer, axis=-1)
    n_ops = 4 * lat.q
    if kind == "pressure":
        assert_roundoff(
            float(np.max(np.abs(rho - 1.02))),
            scale=float(np.max(np.sum(np.abs(layer), -1))),
            n_ops=n_ops,
            dtype="float64",
            label=f"zh_rho_{name}_{axis}_{side}",
        )
        u = np.zeros((layer.shape[0], lat.d))
        sgn = 1.0 if side == 0 else -1.0
        src = _layer(f_str, axis, side).reshape(-1, lat.q)
        par = [i for i, v in enumerate(lat.velocities) if v[axis] == 0]
        out = [i for i, v in enumerate(lat.velocities) if sgn * v[axis] < 0]
        u[:, axis] = sgn * (1.0 - (src[:, par].sum(-1) + 2.0 * src[:, out].sum(-1)) / 1.02)
        rho_ref = np.full(layer.shape[0], 1.02)
    else:
        u = np.broadcast_to(np.asarray(_velocity(lat.d)), (layer.shape[0], lat.d))
        rho_ref = rho
    for a in range(lat.d):
        target = rho_ref * u[:, a]
        defect = float(np.max(np.abs(layer @ c[:, a] - target)))
        scale = float(np.max(np.abs(layer) @ np.abs(c[:, a]) + np.abs(target)))
        assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"zh_{kind}_{name}_{axis}{side}_m{a}")


# --------------------------------------------------------------------------------------------
# unit checklist: config, shape/dtype/jit/vmap, AD, retracing
# --------------------------------------------------------------------------------------------


def _apply(b, lat):
    f = jnp.ones((*_shape(lat), lat.q))
    return b.apply(lat, f, f, 0.0, {})


INVALID = {
    "bounce_back_axis_negative": ("axis", lambda: HalfwayBounceBack(axis=-1, side=0)),
    "bounce_back_axis_lattice": ("axis", lambda: _apply(HalfwayBounceBack(axis=2, side=0), d2q9())),
    "bounce_back_side": ("side", lambda: HalfwayBounceBack(axis=0, side=2)),
    "bounce_back_wall_velocity_length": (
        "wall_velocity",
        lambda: _apply(HalfwayBounceBack(axis=0, side=0, wall_velocity=(0.0, 0.1, 0.0)), d2q9()),
    ),
    "bounce_back_wall_velocity_normal": (
        "wall_velocity",
        lambda: HalfwayBounceBack(axis=1, side=1, wall_velocity=(0.1, 0.01)),
    ),
    "bounce_back_rho_wall": ("rho_wall", lambda: HalfwayBounceBack(axis=0, side=0, rho_wall=0.0)),
    "zou_he_velocity_axis": ("axis", lambda: ZouHeVelocity(axis=3, side=0, velocity=(0.1, 0.0, 0.0))),
    "zou_he_velocity_axis_lattice": (
        "axis",
        lambda: ZouHeVelocity(axis=2, side=0, velocity=(0.0, 0.0, 0.1)).incoming(d2q9()),
    ),
    "zou_he_velocity_side": ("side", lambda: ZouHeVelocity(axis=0, side=-1, velocity=(0.1, 0.0))),
    "zou_he_velocity_length": ("velocity", lambda: _apply(ZouHeVelocity(axis=0, side=0, velocity=(0.1, 0.0)), d3q19())),
    "zou_he_velocity_normal": ("velocity", lambda: ZouHeVelocity(axis=1, side=0, velocity=(0.0, -1.0))),
    "zou_he_pressure_axis": ("axis", lambda: _apply(ZouHePressure(axis=2, side=1, rho=1.0), d2q9())),
    "zou_he_pressure_side": ("side", lambda: ZouHePressure(axis=0, side=3, rho=1.0)),
    "zou_he_pressure_rho": ("rho", lambda: ZouHePressure(axis=0, side=1, rho=-1.0)),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Invalid static configuration raises ValueError naming the field (contract section 2.2 table)."""
    field, make = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()


def test_int_config_accepted():
    """Integer static configuration is coerced to float: wall_velocity, rho_wall, velocity and rho."""
    b = HalfwayBounceBack(axis=1, side=0, wall_velocity=(0, 0), rho_wall=1)
    assert b.wall_velocity == (0.0, 0.0)
    assert isinstance(b.rho_wall, float)
    zv = ZouHeVelocity(axis=0, side=1, velocity=(0, 0))
    assert zv.velocity == (0.0, 0.0)
    assert all(isinstance(v, float) for v in zv.velocity)
    zp = ZouHePressure(axis=0, side=0, rho=1)
    assert isinstance(zp.rho, float)
    lat = d2q9()
    f = _pops(lat, 4)
    g = np.asarray(zp.apply(lat, f, f, 0, {}))
    assert_roundoff(
        float(np.max(np.abs(g[0].sum(-1) - 1.0))),
        scale=float(np.max(np.abs(g[0]).sum(-1))),
        n_ops=4 * lat.q,
        dtype="float64",
        label="zh_int_rho",
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", NAMES)
def test_shape_dtype_jit_vmap(name, dtype):
    """Shape and dtype contract: (*grid, q) kept, float32 stays float32; jit, vmap and eager agree at round-off."""
    lat = lattice(name)
    tag = np.dtype(dtype).name
    f_post, f_str = _pops(lat, 5, dtype), _pops(lat, 6, dtype)
    batch_post = jnp.stack([f_post, 1.01 * f_post])
    batch_str = jnp.stack([f_str, 0.99 * f_str])
    for key, b in _boundaries(lat, lat.d - 1, 1).items():
        g = b.apply(lat, f_post, f_str, 0.0, {})
        assert g.shape == f_str.shape
        assert g.dtype == dtype
        gj = jax.jit(lambda p, s, b=b: b.apply(lat, p, s, 0.0, {}))(f_post, f_str)
        assert gj.dtype == dtype
        assert_array_roundoff(gj, g, n_ops=8 * lat.q, dtype=tag, label=f"{name}_{key}_jit_{tag}")
        gv = jax.vmap(lambda p, s, b=b: b.apply(lat, p, s, 0.0, {}))(batch_post, batch_str)
        assert gv.shape == batch_str.shape
        assert gv.dtype == dtype
        for k in range(2):
            ref = b.apply(lat, batch_post[k], batch_str[k], 0.0, {})
            assert_array_roundoff(gv[k], ref, n_ops=8 * lat.q, dtype=tag, label=f"{name}_{key}_vmap{k}_{tag}")


@pytest.mark.parametrize("name", NAMES)
def test_check_grads(name):
    """Boundary apply is affine (bounce-back) or rational (Zou-He) in f: fwd and rev check_grads, order 1."""
    lat = lattice(name)
    f_post, f_str = _pops(lat, 7), _pops(lat, 8)
    for b in _boundaries(lat, 0, 0).values():
        check_grads(
            lambda p, s, b=b: b.apply(lat, jnp.asarray(p), jnp.asarray(s), 0.0, {}),
            (f_post, f_str),
            order=1,
            modes=("fwd", "rev"),
        )


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    lat = d2q9()
    walls = (
        HalfwayBounceBack(axis=1, side=0, wall_velocity=(0.1, 0.0)),
        ZouHeVelocity(axis=0, side=0, velocity=(0.05, 0.0)),
    )

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(p, s):
        for b in walls:
            s = b.apply(lat, p, s, 0.0, {})
        return s

    jr = jax.jit(run)
    jr(_pops(lat, 9), _pops(lat, 10))
    jr(_pops(lat, 11), _pops(lat, 12))
