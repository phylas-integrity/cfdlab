"""cfdlab.sph.walls: SPHState, the Adami dummy wall, the mirror wall and the wall-particle lattice (section 3.5).

Sections: dummy-wall hand values, the dummy-wall pressure of a hydrostatic column against a dense NumPy evaluation of
the section 3.5 formula, wall_layers counts and hand lattices, mirror ghosts (exact mirror positions, mirrored values,
overflow), then the unit checklist (invalid config, int config, shape/dtype/jit/vmap, check_grads, retracing).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.particles.cell_list import CellListSpec, neighbour_list
from cfdlab.particles.container import ParticleContainer
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.kernels import WendlandC2
from cfdlab.sph.operators import pair_geometry
from cfdlab.sph.walls import AbstractSPHWall, DummyWall, MirrorWall, SPHState, wall_layers
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

C_PAIR = 12  # flops of one dummy-wall pair term (gather, kernel weight, g . x_wf, products, sums)


def _state(x, rho, is_wall, v=None, active=None, vol=None, dtype=jnp.float64):
    x = jnp.asarray(x, dtype)
    cap, d = x.shape
    c = ParticleContainer(
        positions=x,
        velocities=jnp.zeros_like(x) if v is None else jnp.asarray(v, dtype),
        volumes=jnp.ones(cap, dtype) if vol is None else jnp.asarray(vol, dtype),
        active=jnp.ones(cap, bool) if active is None else jnp.asarray(active, bool),
        overflow=jnp.zeros((), bool),
        ndim=d,
    )
    return SPHState(
        particles=c, rho=jnp.asarray(rho, dtype), is_wall=jnp.asarray(is_wall, bool), nl_overflow=jnp.zeros((), bool)
    )


def _spec(lower, upper, cutoff, max_per_cell=32, max_neighbours=64):
    d = len(lower)
    return CellListSpec(
        lower=lower,
        upper=upper,
        periodic=(False,) * d,
        cutoff=cutoff,
        max_per_cell=max_per_cell,
        max_neighbours=max_neighbours,
        ndim=d,
    )


def _pg(s, spec, h):
    nl = eqx.filter_jit(neighbour_list)(s.particles, spec)
    assert not bool(nl.overflow)
    return eqx.filter_jit(pair_geometry)(
        s.particles.positions, s.particles.active, nl, spec, WendlandC2(ndim=spec.ndim), h
    )


# --------------------------------------------------------------------------------------------
# dummy wall: hand values
# --------------------------------------------------------------------------------------------


def _hand(dtype=jnp.float64):
    """Wall w0 at the origin with fluid a = (0, 1), b = (1, 0) at r = h = 1; wall w1 at (-1, 0); wall w2 far away."""
    x = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [8.0, 8.0]]
    rho = [1.0, 1.1, 0.9, 1.0, 1.0]
    is_wall = [True, False, False, True, True]
    s = _state(x, rho, is_wall, v=[[0.3, 0.1]] * 5, dtype=dtype)
    spec = _spec((-2.0, -2.0), (10.0, 10.0), 2.0, max_neighbours=4)
    eos = TaitEOS(rho0=1.0, c0=1.0, gamma=1.0)  # p = rho - 1
    return s, _pg(s, spec, 1.0), eos, jnp.asarray([0.0, -1.0], dtype)


@pytest.mark.slow  # measured 14.5 s on the loaded laptop (amendment 1 ruling applies)
def test_dummy_hand_values():
    """Adami, Hu and Adams (2012) eq. 27 by hand: equal weights W_wa = W_wb, so p_w0 = (p_a + p_b)/2 + rho_a/2.

    g . x_wa = (0, -1) . (0, -1) = 1 and g . x_wb = 0; p_a = 0.1, p_b = -0.1, so p_w0 = 0.55 and rho_w0 =
    eos.density(0.55) = 1.55 (Tait with gamma = 1). Wall w1 sees only fluid a at r = sqrt(2) (wall w0 is not a fluid
    neighbour): p_w1 = p_a + rho_a g . (x_w1 - x_a) = 0.1 + 1.1. Wall w2 has no fluid neighbour: p = 0, rho = rho0.
    Fluid slots keep rho and get p = eos.pressure(rho); wall velocities are zero (no slip).
    """
    s, pg, eos, g = _hand()
    p, rho, v = DummyWall(n_layers=3).wall_values(s, pg, eos, g)
    p_ref = np.array([0.55, 0.1, -0.1, 1.2, 0.0])
    rho_ref = np.array([1.55, 1.1, 0.9, 2.2, 1.0])
    v_ref = np.array([[0.0, 0.0], [0.3, 0.1], [0.3, 0.1], [0.0, 0.0], [0.0, 0.0]])
    assert_array_roundoff(p, p_ref, n_ops=C_PAIR * 4, dtype="float64", label="dummy_hand_p")
    assert_array_roundoff(rho, rho_ref, n_ops=C_PAIR * 4, dtype="float64", label="dummy_hand_rho")
    assert jnp.array_equal(v, jnp.asarray(v_ref))
    assert jnp.array_equal(rho[1:3], s.rho[1:3])


def test_dummy_refresh_is_identity():
    """Dummy-wall particles are fixed: refresh returns the state unchanged (bitwise)."""
    s, _, _, _ = _hand()
    r = DummyWall().refresh(s)
    for a, b in zip(jax.tree.leaves(r), jax.tree.leaves(s), strict=True):
        assert jnp.array_equal(a, b)


# --------------------------------------------------------------------------------------------
# dummy wall: hydrostatic column against the dense section 3.5 formula
# --------------------------------------------------------------------------------------------


def _column(nx=10, dtype=jnp.float64):
    """Tank fluid [0, 1] x [0, 0.5] at dx = 1/nx, 3 dummy layers on bottom, left and right (walls up to y = 0.75).

    Fluid density eos.density(rho0 g (H - y)) with g = 1, c0 = 10 sqrt(g H), h = 1.3 dx (contract section 8 tank).
    """
    dx, big_h = 1.0 / nx, 0.5
    h = 1.3 * dx
    idx = np.stack(np.meshgrid(np.arange(nx), np.arange(round(big_h * nx)), indexing="ij"), -1).reshape(-1, 2)
    xf = (idx + 0.5) * dx
    xw = np.asarray(wall_layers((0.0, 0.0), (1.0, 0.75), dx, 3, ("left", "right", "bottom")))
    x = np.concatenate([xf, xw])
    is_wall = np.arange(x.shape[0]) >= xf.shape[0]
    eos = TaitEOS(rho0=1.0, c0=10.0 * math.sqrt(big_h))
    rho = np.where(is_wall, 1.0, np.asarray(eos.density(jnp.asarray(big_h - x[:, 1]))))
    s = _state(x, rho, is_wall, dtype=dtype)
    spec = _spec((-0.5, -0.5), (1.5, 1.0), 2.0 * h, max_per_cell=16, max_neighbours=40)
    return s, _pg(s, spec, h), eos, jnp.asarray([0.0, -1.0], dtype), h


def _dense_dummy(x, rho, is_wall, eos, g, h):
    """Dense O(n^2) NumPy evaluation of p_w = (sum_f p_f W_wf + g . sum_f rho_f x_wf W_wf) / sum_f W_wf.

    Returns p_w on every slot (fluid slots: eos pressure) and the summed magnitude of the numerator terms over the
    denominator (the round-off scale of each p_w).
    """
    p = np.asarray(eos.pressure(jnp.asarray(rho)))
    xwf = x[:, None, :] - x[None, :, :]
    r = np.sqrt(np.sum(xwf * xwf, axis=-1))
    pair = is_wall[:, None] & ~is_wall[None, :] & (r < 2.0 * h)
    w = np.where(pair, np.asarray(WendlandC2(ndim=2).W(jnp.asarray(r), h)), 0.0)
    terms = w * (p[None, :] + rho[None, :] * (xwf @ np.asarray(g)))
    den = np.sum(w, axis=1)
    safe = np.where(den > 0, den, 1.0)
    pw = np.where(den > 0, np.sum(terms, axis=1) / safe, 0.0)
    mag = np.where(den > 0, np.sum(np.abs(terms), axis=1) / safe, 0.0)
    return np.where(is_wall, pw, p), np.where(is_wall, mag, np.abs(p))


@pytest.mark.slow  # measured 19.8 s on the loaded laptop (amendment 1 ruling applies)
def test_dummy_hydrostatic_column_formula():
    """Dummy-wall pressure of a hydrostatic column equals the Adami, Hu and Adams (2012) eq. 27 sum at round-off.

    Reference: dense NumPy pair search of section 3.5 (fluid neighbours only); scale per wall particle the summed
    numerator magnitude over the kernel sum. The kernel-truncation error against rho g (H - y) is not asserted
    (contract section 9: exact reproduction of the formula only); the first bottom layer is pressurized above the fluid
    average, as the g term demands.
    """
    s, pg, eos, g, h = _column()
    x, rho, is_wall = (np.asarray(a) for a in (s.particles.positions, s.rho, s.is_wall))
    p, rho_w, v = DummyWall().wall_values(s, pg, eos, g)
    p_ref, mag = _dense_dummy(x, rho, is_wall, eos, np.asarray(g), h)
    k = pg.j.shape[1]
    assert_roundoff(
        float(np.max(np.abs(np.asarray(p) - p_ref))),
        scale=float(np.max(mag)),
        n_ops=C_PAIR * k,
        dtype="float64",
        label="dummy_column_p",
    )
    assert_array_roundoff(
        rho_w,
        np.where(is_wall, np.asarray(eos.density(jnp.asarray(p_ref))), rho),
        n_ops=C_PAIR * k,
        dtype="float64",
        label="dummy_column_rho",
    )
    assert jnp.array_equal(v[is_wall], jnp.zeros((int(is_wall.sum()), 2)))
    bottom = is_wall & (x[:, 1] < 0) & (x[:, 1] > -0.1) & (x[:, 0] > 0.2) & (x[:, 0] < 0.8)
    assert np.min(np.asarray(p)[bottom]) > np.mean(p_ref[~is_wall])


# --------------------------------------------------------------------------------------------
# wall_layers
# --------------------------------------------------------------------------------------------


def test_wall_layers_hand_lattices():
    """Wall lattice by hand: cell centres outside the box on the named sides, corners filled.

    [0, 1]^2 at dx = 0.5 with one layer: bottom only gives (0.25, -0.25), (0.75, -0.25); left and bottom add the
    corner (-0.25, -0.25) and the column (-0.25, 0.25), (-0.25, 0.75). A 2 x 2 x 2 cell cube walled on all six sides
    with one layer has 4^3 - 2^3 = 56 particles.
    """
    a = np.asarray(wall_layers((0.0, 0.0), (1.0, 1.0), 0.5, 1, ("bottom",)))
    assert sorted(map(tuple, a.tolist())) == [(0.25, -0.25), (0.75, -0.25)]
    b = np.asarray(wall_layers((0.0, 0.0), (1.0, 1.0), 0.5, 1, ("left", "bottom")))
    assert sorted(map(tuple, b.tolist())) == [
        (-0.25, -0.25),
        (-0.25, 0.25),
        (-0.25, 0.75),
        (0.25, -0.25),
        (0.75, -0.25),
    ]
    sides = ("left", "right", "bottom", "top", "back", "front")
    c = np.asarray(wall_layers((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 0.5, 1, sides))
    assert c.shape == (56, 3)
    inside = np.all((c > 0.0) & (c < 1.0), axis=1)
    assert not np.any(inside)
    assert len({tuple(p) for p in c.tolist()}) == 56


@pytest.mark.parametrize(("nx", "n_wall"), [(10, 90), (20, 168), (40, 318)])
def test_wall_layers_tank_counts(nx, n_wall):
    """The section 8 tank (3 layers on bottom and both sides, walls up to y = 1.5 H) has the prototype's wall counts.

    Counts 90, 168 and 318 of the contract's hydrostatic table: 3 bottom rows of nx + 6 plus 2 x 3 side columns of
    the n with (n + 1/2) dx < 0.75; every particle lies at least dx/2 outside the fluid box on a lattice of spacing dx.
    """
    dx = 1.0 / nx
    x = np.asarray(wall_layers((0.0, 0.0), (1.0, 0.75), dx, 3, ("left", "right", "bottom")))
    assert x.shape == (n_wall, 2)
    outside = (x[:, 0] < 0.0) | (x[:, 0] > 1.0) | (x[:, 1] < 0.0)
    assert np.all(outside)
    assert_array_roundoff(np.round(x / dx - 0.5), x / dx - 0.5, n_ops=4, dtype="float64", label=f"lattice_{nx}")


# --------------------------------------------------------------------------------------------
# mirror wall
# --------------------------------------------------------------------------------------------


def _mirror_case(normal=(0.0, 1.0), position=0.0, n_fluid=40, n_ghost=40, h=0.1, dtype=jnp.float64, seed=0):
    """Random fluid in [0, 1]^d plus n_ghost wall slots (inactive, at the origin) after the fluid slots."""
    d = len(normal)
    rng = np.random.default_rng(seed)
    xf = rng.uniform(0.0, 1.0, (n_fluid, d))
    cap = n_fluid + n_ghost
    x = np.concatenate([xf, np.zeros((n_ghost, d))])
    v = rng.normal(size=(cap, d))
    rho = 1.0 + 0.1 * rng.uniform(-1.0, 1.0, cap)
    vol = 0.5 + rng.uniform(size=cap)
    is_wall = np.arange(cap) >= n_fluid
    s = _state(x, rho, is_wall, v=v, active=~is_wall, vol=vol, dtype=dtype)
    return s, MirrorWall(normal=normal, position=position, h=h, n_ghost=n_ghost)


def _mirror_ref(s, wall):
    """NumPy mirror map: fluid slots with 0 < n . (x - c) < 2h in ascending order fill the wall slots in order."""
    x, v = np.asarray(s.particles.positions), np.asarray(s.particles.velocities)
    is_wall = np.asarray(s.is_wall)
    axis = int(np.argmax(np.abs(wall.normal)))
    sign = wall.normal[axis]
    dist = sign * (x[:, axis] - wall.position)
    src = np.flatnonzero(~is_wall & (dist > 0) & (dist < 2.0 * wall.h))
    ghosts = np.flatnonzero(is_wall)[: wall.n_ghost]
    xm, vm = x[src].copy(), v[src].copy()
    xm[:, axis] = 2.0 * wall.position - x[src, axis]
    vm[:, axis] = -v[src, axis]
    return src, ghosts, xm, vm, axis


@pytest.mark.parametrize(
    ("normal", "position"),
    [
        pytest.param((0.0, 1.0), 0.0, marks=pytest.mark.slow),  # measured 14.3 s, loaded laptop (amendment 1)
        ((-1.0, 0.0), 1.0),
        ((0.0, -1.0), 0.75),
        ((0.0, 0.0, 1.0), 0.25),
    ],
    ids=["bottom", "right", "top", "3d-bottom"],
)
def test_mirror_positions_exact(normal, position):
    """Mirror ghosts (Libersky et al. 1993) sit exactly at the mirror image 2c - x_d of each fluid particle within 2h.

    Bitwise equal to the NumPy mirror map (same expression), one ghost per band particle in ascending source order;
    the volumes, densities and the tangential velocity are copied, the normal velocity is reversed, unused wall
    slots stay inactive and no overflow is flagged. Fluid slots are untouched.
    """
    s, wall = _mirror_case(normal=normal, position=position)
    r = wall.refresh(s)
    src, ghosts, xm, vm, _ = _mirror_ref(s, wall)
    assert 0 < src.size < wall.n_ghost
    used, unused = ghosts[: src.size], ghosts[src.size :]
    pos, vel = np.asarray(r.particles.positions), np.asarray(r.particles.velocities)
    assert np.array_equal(pos[used], xm)
    assert np.array_equal(vel[used], vm)
    assert np.array_equal(np.asarray(r.rho)[used], np.asarray(s.rho)[src])
    assert np.array_equal(np.asarray(r.particles.volumes)[used], np.asarray(s.particles.volumes)[src])
    assert np.all(np.asarray(r.particles.active)[used])
    assert not np.any(np.asarray(r.particles.active)[unused])
    assert not bool(r.particles.overflow)
    fluid = ~np.asarray(s.is_wall)
    assert np.array_equal(pos[fluid], np.asarray(s.particles.positions)[fluid])
    assert jnp.array_equal(r.is_wall, s.is_wall)


def test_mirror_wall_values():
    """Mirror ghost values: p and rho equal to the source fluid particle, normal velocity reversed (section 3.5).

    Fluid slots get p = eos.pressure(rho) with rho and v unchanged; the gravity argument does not enter.
    """
    s, wall = _mirror_case()
    r = wall.refresh(s)
    eos = TaitEOS(rho0=1.0, c0=10.0)
    pg = _pg(r, _spec((-0.5, -0.5), (1.5, 1.5), 2.0 * wall.h), wall.h)
    p, rho, v = wall.wall_values(r, pg, eos, jnp.asarray([0.0, -1.0]))
    src, ghosts, _, vm, _ = _mirror_ref(s, wall)
    used = ghosts[: src.size]
    p_all = np.asarray(eos.pressure(r.rho))
    assert np.array_equal(np.asarray(p)[used], p_all[src])
    assert np.array_equal(np.asarray(rho)[used], np.asarray(s.rho)[src])
    assert np.array_equal(np.asarray(v)[used], vm)
    fluid = ~np.asarray(s.is_wall)
    assert np.array_equal(np.asarray(p)[fluid], p_all[fluid])
    assert np.array_equal(np.asarray(v)[fluid], np.asarray(s.particles.velocities)[fluid])
    p2, _, _ = wall.wall_values(r, pg, eos, jnp.asarray([0.0, -9.0]))
    assert jnp.array_equal(p, p2)


@pytest.mark.slow  # measured 14.0 s on the loaded laptop (amendment 1 ruling applies)
def test_mirror_overflow_flagged():
    """More band particles than n_ghost: the first n_ghost sources get ghosts and the sticky overflow flag is set."""
    s, wall = _mirror_case(n_ghost=3, h=0.25)
    r = wall.refresh(s)
    src, ghosts, xm, _, _ = _mirror_ref(s, wall)
    assert src.size > 3
    assert bool(r.particles.overflow)
    assert np.array_equal(np.asarray(r.particles.positions)[ghosts], xm[:3])
    narrow = MirrorWall(normal=(0.0, 1.0), position=0.0, h=1e-4, n_ghost=3)
    assert _mirror_ref(r, narrow)[0].size == 0
    assert bool(narrow.refresh(r).particles.overflow)  # sticky: never cleared by a later refresh


# --------------------------------------------------------------------------------------------
# unit checklist
# --------------------------------------------------------------------------------------------

_INVALID = {
    "dummy_n_layers": (lambda: DummyWall(n_layers=0), "n_layers"),
    "mirror_normal_oblique": (lambda: MirrorWall(normal=(0.6, 0.8), position=0.0, h=0.1, n_ghost=4), "normal"),
    "mirror_normal_length": (lambda: MirrorWall(normal=(0.0, 2.0), position=0.0, h=0.1, n_ghost=4), "normal"),
    "mirror_h": (lambda: MirrorWall(normal=(0.0, 1.0), position=0.0, h=0.0, n_ghost=4), "h"),
    "mirror_n_ghost": (lambda: MirrorWall(normal=(0.0, 1.0), position=0.0, h=0.1, n_ghost=0), "n_ghost"),
    "layers_n_layers": (lambda: wall_layers((0.0, 0.0), (1.0, 1.0), 0.1, 0, ("bottom",)), "n_layers"),
    "layers_dx": (lambda: wall_layers((0.0, 0.0), (1.0, 1.0), 0.0, 1, ("bottom",)), "dx"),
    "layers_box": (lambda: wall_layers((0.0, 1.0), (1.0, 1.0), 0.1, 1, ("bottom",)), "upper"),
    "layers_len": (lambda: wall_layers((0.0, 0.0), (1.0, 1.0, 1.0), 0.1, 1, ("bottom",)), "lower"),
    "layers_side": (lambda: wall_layers((0.0, 0.0), (1.0, 1.0), 0.1, 1, ("floor",)), "sides"),
    "layers_side_axis": (lambda: wall_layers((0.0, 0.0), (1.0, 1.0), 0.1, 1, ("front",)), "sides"),
}


@pytest.mark.parametrize("rule", list(_INVALID))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules (n_layers < 1; mirror normal not a unit coordinate vector) plus stricter checks."""
    make, field = _INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()


def test_int_config_accepted():
    """Integer configuration equals its float values (static floats coerced by converter=float)."""
    a = MirrorWall(normal=(0, 1), position=0, h=1, n_ghost=4)
    b = MirrorWall(normal=(0.0, 1.0), position=0.0, h=1.0, n_ghost=4)
    assert a == b
    assert isinstance(a.h, float)
    assert all(isinstance(c, float) for c in a.normal)
    assert jnp.array_equal(
        wall_layers((0, 0), (2, 2), 1, 1, ("bottom",)), wall_layers((0.0, 0.0), (2.0, 2.0), 1.0, 1, ("bottom",))
    )
    assert isinstance(DummyWall(n_layers=2), AbstractSPHWall)


@pytest.mark.slow  # measured 45.1 s (float32) and 29.2 s (float64) on the loaded laptop (amendment 1 ruling)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_shape_dtype_jit_vmap(dtype):
    """wall_values and refresh keep shapes and dtype (float32 stays float32); jit, vmap and eager agree."""
    tag = str(np.dtype(dtype))
    s, pg, eos, g = _hand(dtype)
    wall = DummyWall()
    out = wall.wall_values(s, pg, eos, g)
    jit_out = eqx.filter_jit(wall.wall_values)(s, pg, eos, g)
    rhos = jnp.stack([s.rho, 1.01 * s.rho])
    vm = jax.vmap(lambda r_: wall.wall_values(eqx.tree_at(lambda t: t.rho, s, r_), pg, eos, g))(rhos)
    for a, b, c, shape in zip(out, jit_out, vm, [(5,), (5,), (5, 2)], strict=True):
        assert a.shape == shape
        assert a.dtype == dtype
        assert b.dtype == dtype
        assert c.shape == (2, *shape)
        assert_array_roundoff(b, a, n_ops=C_PAIR * 4, dtype=tag, label=f"dummy_jit_{tag}")
        assert_array_roundoff(c[0], a, n_ops=C_PAIR * 4, dtype=tag, label=f"dummy_vmap_{tag}")
    ms, mw = _mirror_case(dtype=dtype)
    r = mw.refresh(ms)
    rj = eqx.filter_jit(mw.refresh)(ms)
    assert r.particles.positions.dtype == dtype
    assert r.rho.dtype == dtype
    assert jnp.array_equal(rj.particles.positions, r.particles.positions)
    pgm = _pg(r, _spec((-0.5, -0.5), (1.5, 1.5), 2.0 * mw.h), mw.h)
    pm, rm, vmw = mw.wall_values(r, pgm, eos, g)
    assert (pm.dtype, rm.dtype, vmw.dtype) == (dtype, dtype, dtype)
    batch = jax.vmap(lambda x_: mw.refresh(eqx.tree_at(lambda t: t.particles.positions, ms, x_)).particles.positions)
    xb = batch(jnp.stack([ms.particles.positions, ms.particles.positions]))
    assert jnp.array_equal(xb[1], r.particles.positions)


@pytest.mark.slow  # measured 23.2 to 54.7 s on the loaded laptop (amendment 1 ruling applies)
def test_check_grads():
    """The dummy-wall extrapolation is smooth in fluid densities, gravity and positions (away from q = 2): fwd, rev."""
    s, _, eos, g = _hand()
    spec = _spec((-2.0, -2.0), (10.0, 10.0), 2.0, max_neighbours=4)
    nl = neighbour_list(s.particles, spec)
    kernel = WendlandC2(ndim=2)

    def f(x, rho, g_):
        x, rho, g_ = jnp.asarray(x), jnp.asarray(rho), jnp.asarray(g_)
        st = eqx.tree_at(lambda t: (t.particles.positions, t.rho), s, (x, rho))
        pg = pair_geometry(x, st.particles.active, nl, spec, kernel, 1.0)
        return DummyWall().wall_values(st, pg, eos, g_)[:2]

    x0 = s.particles.positions + 0.05 * jnp.asarray(np.random.default_rng(0).normal(size=(5, 2)))
    check_grads(f, (x0, s.rho, g), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted wall evaluations with equal shapes trace once (eqx.debug.assert_max_traces)."""
    s, pg, eos, g = _hand()
    ms, mw = _mirror_case()

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(rho, x):
        p = DummyWall().wall_values(eqx.tree_at(lambda t: t.rho, s, rho), pg, eos, g)[0]
        return p, mw.refresh(eqx.tree_at(lambda t: t.particles.positions, ms, x)).particles.positions

    jr = jax.jit(run)
    jr(s.rho, ms.particles.positions)
    jr(1.01 * s.rho, ms.particles.positions + 1e-3)
