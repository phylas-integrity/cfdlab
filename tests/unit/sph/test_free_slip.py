"""cfdlab.sph.walls free-slip dummy wall: the viscous pair mask and its effect on the WCSPH right-hand side.

Sections: hand values of ``viscous_pair_mask`` (no-slip, free-slip, mirror and no wall), the free-slip law on a
uniform tangential stream in the hydrostatic tank (no viscous wall force), then the unit checklist (invalid config,
shape/dtype/jit/vmap, check_grads of the free-slip right-hand side, retracing).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.particles.cell_list import CellListSpec, neighbour_list
from cfdlab.particles.container import ParticleContainer
from cfdlab.sph.cases import dam_break_state, hydrostatic_tank_state
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.kernels import WendlandC2
from cfdlab.sph.operators import pair_geometry
from cfdlab.sph.walls import DummyWall, MirrorWall, SPHState, viscous_pair_mask
from cfdlab.sph.wcsph import WCSPH
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive

pytestmark = pytest.mark.unit

C_PAIR = 120  # flops of one pair interaction of the full WCSPH right-hand side (row ops_pair)


def _state(x, rho, is_wall, v, dtype=jnp.float64):
    x = jnp.asarray(x, dtype)
    cap, d = x.shape
    c = ParticleContainer(
        positions=x,
        velocities=jnp.asarray(v, dtype),
        volumes=jnp.ones(cap, dtype),
        active=jnp.ones(cap, bool),
        overflow=jnp.zeros((), bool),
        ndim=d,
    )
    return SPHState(
        particles=c, rho=jnp.asarray(rho, dtype), is_wall=jnp.asarray(is_wall, bool), nl_overflow=jnp.zeros((), bool)
    )


_SPEC = CellListSpec(
    lower=(-2.0, -2.0),
    upper=(10.0, 10.0),
    periodic=(False, False),
    cutoff=2.0,
    max_per_cell=32,
    max_neighbours=4,
    ndim=2,
)


def _hand(dtype=jnp.float64):
    """Wall w0 at the origin, fluid a = (0, 1) and b = (1, 0) at r = h = 1, wall w1 at (-1, 0), wall w2 far away."""
    x = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [8.0, 8.0]]
    v = [[0.0, 0.0], [0.3, -0.2], [-0.1, 0.1], [0.0, 0.0], [0.0, 0.0]]
    s = _state(x, [1.0, 1.1, 0.9, 1.0, 1.0], [True, False, False, True, True], v, dtype)
    nl = eqx.filter_jit(neighbour_list)(s.particles, _SPEC)
    assert not bool(nl.overflow)
    pg = eqx.filter_jit(pair_geometry)(s.particles.positions, s.particles.active, nl, _SPEC, WendlandC2(ndim=2), 1.0)
    return s, pg


def _pairs(s, pg, mask):
    """Set of ``(i, j)`` pairs with ``mask`` true."""
    j = np.asarray(pg.j)
    return {(int(i), int(j[i, k])) for i, k in zip(*np.nonzero(np.asarray(mask)), strict=True)}


@pytest.mark.slow  # measured 6.8 to 52.3 s on the loaded laptop (first-test compile)
def test_viscous_mask_hand_values():
    """Free slip (Adami, Hu and Adams 2012, free-slip case): the wall enters no viscous pair; no slip keeps all pairs.

    Real pairs of the hand state (r < 2h = 2): w0-a, w0-b, w0-w1, a-b (r = sqrt 2), a-w1 (sqrt 2), b-w1 (2, excluded
    as r = 2h). The free-slip mask keeps only the fluid-fluid pairs a-b and b-a; the no-slip dummy wall, the mirror
    wall and no wall return ``pg.mask`` unchanged.
    """
    s, pg = _hand()
    every = _pairs(s, pg, pg.mask)
    assert every == {(0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (2, 0), (2, 1), (3, 0), (3, 1)}
    assert _pairs(s, pg, viscous_pair_mask(DummyWall(free_slip=True), s, pg)) == {(1, 2), (2, 1)}
    mirror = MirrorWall(normal=(0.0, 1.0), position=0.0, h=1.0, n_ghost=2)
    for wall in (DummyWall(), DummyWall(free_slip=False), mirror, None):
        assert jnp.array_equal(viscous_pair_mask(wall, s, pg), pg.mask)


def _tank_rhs(wall, alpha, nu, u=0.5):
    """Fluid accelerations of the nx = 4 hydrostatic tank with every fluid particle moving at ``(u, 0)``."""
    s, cfg = hydrostatic_tank_state(4)
    v = jnp.where(s.is_wall[:, None], 0.0, jnp.asarray([u, 0.0]))
    s = eqx.tree_at(lambda t: t.particles.velocities, s, v)
    model = WCSPH(
        kernel=WendlandC2(ndim=2),
        eos=cfg["eos"],
        spec=cfg["spec"],
        h=cfg["h"],
        alpha=alpha,
        nu=nu,
        wall=wall,
        ops_pair=C_PAIR,
        cap=s.rho.shape[0],
    )
    tend = model.explicit_rhs(s, 0.0, {"g": cfg["g"]})
    assert not bool(tend.nl_overflow)
    fl = ~np.asarray(s.is_wall)
    return np.asarray(tend.particles.velocities)[fl], cfg["spec"].max_neighbours


@pytest.mark.slow  # measured 11.6 to 21.9 s for [av] on the loaded laptop (tank compile), 1.5 to 2.0 s the others
@pytest.mark.parametrize(("alpha", "nu"), [(0.1, 0.0), (0.0, 0.01), (0.1, 0.01)], ids=["av", "morris", "both"])
def test_free_slip_uniform_stream_feels_no_viscous_wall_force(alpha, nu):
    """Free-slip wall law: a uniform tangential stream ``(u, 0)`` over a free-slip floor feels no viscous force.

    Fluid-fluid pairs have ``v_ij = 0``, so with the wall excluded from the viscous sums (free slip, Adami, Hu and
    Adams 2012) the artificial and Morris viscosities vanish and the right-hand side equals the inviscid one (pressure
    and gravity). Non-vacuous: the no-slip wall (``v_w = 0``) drags the near-wall fluid, ``a_x < 0`` at some particle.
    """
    a_free, k = _tank_rhs(DummyWall(free_slip=True), alpha, nu)
    a_inv, _ = _tank_rhs(DummyWall(free_slip=True), 0.0, 0.0)
    assert_array_roundoff(a_free, a_inv, n_ops=C_PAIR * k, dtype="float64", label=f"free_slip_stream_{alpha}_{nu}")
    a_noslip, _ = _tank_rhs(DummyWall(), alpha, nu)
    a_noslip_inv, _ = _tank_rhs(DummyWall(), 0.0, 0.0)
    drag = a_noslip_inv[:, 0] - a_noslip[:, 0]
    assert_positive([drag.max()], scale=float(np.abs(a_noslip_inv).max()), label=f"no_slip_drag_{alpha}_{nu}")


# --------------------------------------------------------------------------------------------
# unit checklist
# --------------------------------------------------------------------------------------------


def test_invalid_config_raises():
    """Section 2.2 ValueError rule: ``n_layers < 1`` is rejected for the free-slip wall as for the no-slip wall."""
    with pytest.raises(ValueError, match="n_layers"):
        DummyWall(n_layers=0, free_slip=True)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_shape_dtype_jit_vmap(dtype):
    """viscous_pair_mask: bool ``(cap, k)`` for every float dtype; jit, vmap and eager agree bitwise."""
    s, pg = _hand(dtype)
    wall = DummyWall(free_slip=True)
    m = viscous_pair_mask(wall, s, pg)
    assert m.shape == pg.mask.shape
    assert m.dtype == jnp.bool_
    assert jnp.array_equal(eqx.filter_jit(viscous_pair_mask)(wall, s, pg), m)
    walls = jnp.stack([s.is_wall, jnp.zeros_like(s.is_wall)])
    vm = jax.vmap(lambda w: viscous_pair_mask(wall, eqx.tree_at(lambda t: t.is_wall, s, w), pg))(walls)
    assert vm.shape == (2, *m.shape)
    assert jnp.array_equal(vm[0], m)
    assert jnp.array_equal(vm[1], pg.mask)


def _hand_model(wall):
    return WCSPH(
        kernel=WendlandC2(ndim=2),
        eos=TaitEOS(rho0=1.0, c0=10.0),
        spec=_SPEC,
        h=1.0,
        alpha=0.0,
        nu=0.01,
        wall=wall,
        ops_pair=C_PAIR,
        cap=5,
    )


@pytest.mark.slow  # measured 14.0 to 148.0 s on the loaded laptop
def test_check_grads():
    """The free-slip alpha = 0 Morris right-hand side is smooth in v and rho (the mask carries no tangent): fwd, rev."""
    s, _ = _hand()
    model = _hand_model(DummyWall(free_slip=True))

    def f(v, rho):
        st = eqx.tree_at(lambda t: (t.particles.velocities, t.rho), s, (jnp.asarray(v), jnp.asarray(rho)))
        tend = model.explicit_rhs(st, 0.0, {"g": jnp.asarray([0.0, -1.0])})
        return tend.particles.velocities, tend.rho

    check_grads(f, (s.particles.velocities, s.rho), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted free-slip right-hand sides with equal shapes trace once (eqx.debug.assert_max_traces)."""
    s, _ = _hand()
    model = _hand_model(DummyWall(free_slip=True))

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(v):
        return model.explicit_rhs(eqx.tree_at(lambda t: t.particles.velocities, s, v), 0.0, {}).particles.velocities

    jr = jax.jit(run)
    jr(s.particles.velocities)
    jr(2.0 * s.particles.velocities)


def test_dam_break_free_slip_case():
    """P09-C05 free-slip case (human ruling 2026-11-26): same state as the no-slip case, free-slip dummy wall."""
    s0, c0 = dam_break_state(4)
    s1, c1 = dam_break_state(4, free_slip=True)
    for a, b in zip(jax.tree.leaves(s0), jax.tree.leaves(s1), strict=True):
        assert jnp.array_equal(a, b)
    assert c0["wall"] == DummyWall(n_layers=3)
    assert c1["wall"] == DummyWall(n_layers=3, free_slip=True)
    assert {k for k in c0 if k != "wall"} == {k for k in c1 if k != "wall"}
