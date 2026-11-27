"""cfdlab.bc.staggered: MAC velocity and cell-scalar boundary conditions (contract Phase 05 section 3).

Sections: helpers, hand values, closure polynomial exactness, Couette and Poiseuille (section 11 item 4),
NaN-fill (interior rows never read normal-axis or corner ghosts), outflow tendency order, consistency of
pad / pad_velocity / apply_normal, boundary data, scalar BC, validation, jit/vmap/dtype/AD/retracing.
"""

from fractions import Fraction

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import ConvectiveOutflow, Dirichlet, GhostBC, Inflow, Neumann, NoSlip, Periodic
from cfdlab.bc.staggered import FreeSlip, StaggeredScalarBC, StaggeredVelocityBC, uniform_twin
from cfdlab.core.field import point_shape
from cfdlab.core.interfaces import Field
from cfdlab.fd.weights import fornberg_weights
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

ORDERS = [2, 4]
RNG = np.random.default_rng(20261119)
FACES = ("face0", "face1", "face2")


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def _grid(shape, periodic, halo=2, upper=None):
    upper = tuple(1.0 for _ in shape) if upper is None else upper
    return StaggeredGrid(shape=shape, lower=tuple(0.0 for _ in shape), upper=upper, periodic=periodic, halo=halo)


def _zeros_state(grid, dtype=jnp.float64):
    return tuple(jnp.zeros(point_shape(grid, FACES[d]), dtype=dtype) for d in range(grid.ndim))


def _random_state(grid, dtype=jnp.float64):
    return tuple(jnp.asarray(RNG.standard_normal(point_shape(grid, FACES[d])), dtype=dtype) for d in range(grid.ndim))


def _padded_axis(grid, d, m):
    """Coordinates of component d along axis m over the padded extent (faces on m == d, centers otherwise)."""
    n, hh, h = grid.shape[m], grid.halo, grid.spacing[m]
    if m == d:
        npts = n if grid.periodic[m] else n + 1
        return grid.lower[m] + h * np.arange(-hh, npts + hh)
    return grid.lower[m] + h * (np.arange(-hh, n + hh) + 0.5)


def _lap_interior(padded, grid, d):
    """Three-point Laplacian on every point of the unpadded component d (ghosts read one layer)."""
    hh = grid.halo
    core = tuple(slice(hh, padded.shape[m] - hh) for m in range(grid.ndim))
    out = jnp.zeros_like(padded[core])
    for k in range(grid.ndim):
        lo = tuple(slice(hh - 1, padded.shape[m] - hh - 1) if m == k else core[m] for m in range(grid.ndim))
        hi = tuple(slice(hh + 1, padded.shape[m] - hh + 1) if m == k else core[m] for m in range(grid.ndim))
        out = out + (padded[hi] - 2.0 * padded[core] + padded[lo]) / grid.spacing[k] ** 2
    return out


def _unknown(arr, grid, d):
    """Drop the boundary-face slabs (data) of component d on its wall axis."""
    if grid.periodic[d]:
        return arr
    return arr[tuple(slice(1, -1) if m == d else slice(None) for m in range(grid.ndim))]


# --------------------------------------------------------------------------------------------
# hand values
# --------------------------------------------------------------------------------------------


def test_order2_hand_values():
    """Order 2: homogeneous no-slip tangential ghost is -u_0, free-slip ghost u_0, normal wall faces 0 and U_n."""
    g = _grid((4, 3), (True, False), halo=1)
    bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (NoSlip((0.0, 0.0)), FreeSlip())), order=2)
    u, v = _random_state(g)
    pu, pv = bc.pad_velocity((u, v), g, 0.0, None)
    assert pu.shape == (6, 5)
    assert pv.shape == (6, 6)
    np.testing.assert_array_equal(np.asarray(pu[1:-1, 0]), -np.asarray(u[:, 0]))
    np.testing.assert_array_equal(np.asarray(pu[1:-1, -1]), np.asarray(u[:, -1]))
    np.testing.assert_array_equal(np.asarray(pv[1:-1, 1]), np.zeros(4))
    np.testing.assert_array_equal(np.asarray(pv[1:-1, -2]), np.zeros(4))
    moving = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (NoSlip((2.0, 0.5)), FreeSlip())), order=2)
    au, av = moving.apply_normal((u, v), g, 0.0, None)
    np.testing.assert_array_equal(np.asarray(av[:, 0]), np.full(4, 0.5))
    np.testing.assert_array_equal(np.asarray(av[:, 1:-1]), np.asarray(v[:, 1:-1]))
    np.testing.assert_array_equal(np.asarray(au), np.asarray(u))
    pu2, _ = moving.pad_velocity((u, v), g, 0.0, None)
    np.testing.assert_array_equal(np.asarray(pu2[1:-1, 0]), 4.0 - np.asarray(u[:, 0]))


# --------------------------------------------------------------------------------------------
# closure polynomial exactness
# --------------------------------------------------------------------------------------------


def _monomials(rule, p):
    if rule == "freeslip":
        return [0, *range(2, p + 1)]
    return list(range(p + 1 if rule == "outflow" else p))


def _poly_profile(m):
    """Velocity profile (1 + cos(2 pi x) / 2) y^m in both components (Inflow callable)."""

    def fn(x, t, params):
        val = (1.0 + 0.5 * jnp.cos(2.0 * jnp.pi * x[..., 0])) * x[..., 1] ** m
        return jnp.stack([val, val], axis=-1)

    return fn


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rule", ["inflow", "freeslip", "outflow"])
def test_closure_polynomial_exactness(rule, order):
    """Closure exactness (Fornberg 1988 interpolation): ghosts reproduce y^m to degree p-1 (inflow) or p (else).

    The low side of the wall axis carries the rule under test, the high side convective outflow
    (exact to degree p); the normal component is extrapolated with degree p - 1 (exact to y^(p-1)).
    """
    g = _grid((5, 9), (True, False), halo=2)
    for m in _monomials(rule, order):
        prof = _poly_profile(m)
        low = {"inflow": Inflow(profile=prof), "freeslip": FreeSlip(), "outflow": ConvectiveOutflow(speed=1.0)}[rule]
        bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (low, ConvectiveOutflow(speed=1.0))), order=order)
        u = tuple(prof(jnp.asarray(g.coordinates(FACES[d])), 0.0, None)[..., d] for d in range(2))
        padded = bc.pad_velocity(u, g, 0.0, None)
        for d in range(2):
            if d == 1 and (rule == "freeslip" or m > order - 1):
                continue  # free slip sets v = 0 on the wall; the normal extrapolation is degree p - 1
            xs = np.meshgrid(_padded_axis(g, d, 0), _padded_axis(g, d, 1), indexing="ij")
            exact = (1.0 + 0.5 * np.cos(2.0 * np.pi * xs[0])) * xs[1] ** m
            assert_array_roundoff(
                padded[d], exact, n_ops=2 * order + 2, dtype="float64", label=f"{rule}{order}_m{m}_c{d}"
            )


def test_order4_noslip_tangential_ghost_not_mirror():
    """Order 4 no-slip ghost is the cubic closure 3.2 g - 3 u0 + u1 - 0.2 u2, not -u0 (asymmetric viscous operator)."""
    g = _grid((3, 6), (True, False), halo=2)
    bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (NoSlip((0.0, 0.0)), NoSlip((0.0, 0.0)))), order=4)
    u, v = _random_state(g)
    pu, _ = bc.pad_velocity((u, v), g, 0.0, None)
    expect = -3.0 * u[:, 0] + u[:, 1] - 0.2 * u[:, 2]
    assert_array_roundoff(pu[2:-2, 1], expect, n_ops=4, dtype="float64", label="order4_noslip_ghost0")


# --------------------------------------------------------------------------------------------
# Couette and Poiseuille (contract section 11 item 4)
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
def test_couette_exact_both_orders(order):
    """Couette flow u = U y is a steady solution of nu Lap u = 0 at round-off for closure orders 2 and 4."""
    big_u = 1.5
    g = _grid((4, 8), (True, False), halo=2)
    bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (NoSlip((0.0, 0.0)), NoSlip((big_u, 0.0)))), order=order)
    u = big_u * g.coordinates("face0")[..., 1]
    pu, pv = bc.pad_velocity((u, jnp.zeros(point_shape(g, "face1"))), g, 0.0, None)
    lap = _lap_interior(pu, g, 0)
    # scale: summed magnitudes of the three-point difference, 4 max|u| / h^2
    scale = 4.0 * big_u / g.spacing[1] ** 2
    assert_roundoff(float(jnp.max(jnp.abs(lap))), scale=scale, n_ops=8, dtype="float64", label=f"couette{order}")
    assert float(jnp.max(jnp.abs(pv))) == 0.0


def _poiseuille(ny, order, steps=200):
    """Forward Euler on u_t = nu Lap u + G in a periodic-x channel, from the exact Poiseuille profile."""
    nu, big_g = 0.1, 1.0
    g = _grid((4, ny), (True, False), halo=2)
    bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (NoSlip((0.0, 0.0)), NoSlip((0.0, 0.0)))), order=order)
    y = g.coordinates("face0")[..., 1]
    exact = big_g / (2.0 * nu) * y * (1.0 - y)
    v = jnp.zeros(point_shape(g, "face1"))
    dt = 0.25 * g.spacing[1] ** 2 / nu

    def step(_, u):
        pu, _ = bc.pad_velocity((u, v), g, 0.0, None)
        return u + dt * (nu * _lap_interior(pu, g, 0) + big_g)

    u = jax.jit(lambda u0: jax.lax.fori_loop(0, steps, step, u0))(exact)
    return float(jnp.max(jnp.abs(u - exact))), u, exact


@pytest.mark.parametrize("ny", [8, 16, 32])
def test_poiseuille_exact_with_order4(ny):
    """Poiseuille u = G y (1 - y) / (2 nu) stays exact for 200 steps with order 4 (section 11 item 4: 0.0)."""
    _, u, exact = _poiseuille(ny, 4)
    assert_array_roundoff(u, exact, n_ops=200 * 12, dtype="float64", label=f"poiseuille4_ny{ny}")


def test_poiseuille_order2_error_is_second_order():
    """Order-2 closure is not exact for Poiseuille: error O(h^2) after 200 steps (section 11: 1.95e-2 to 1.17e-3)."""
    hs, errs = [], []
    for ny in (8, 16, 32):
        err, _, _ = _poiseuille(ny, 2)
        hs.append(1.0 / ny)
        errs.append(err)
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.25, label="poiseuille2", n_ops_hint=200 * 8)


# --------------------------------------------------------------------------------------------
# NaN fill: interior rows never read normal-axis ghosts or corners
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("shape", [(6, 7), (4, 5, 6)])
def test_nan_fill_normal_and_corner_ghosts_unread(order, shape):
    """Three-point viscous rows on unknown faces read neither normal-axis ghosts beyond a boundary face nor corners."""
    ndim = len(shape)
    periodic = (False, False, True)[:ndim]
    g = _grid(shape, periodic, halo=2)
    walls = (NoSlip(tuple(0.1 * (k + 1) for k in range(ndim))), FreeSlip())
    rules = tuple(walls if not periodic[k] else (Periodic(), Periodic()) for k in range(ndim))
    bc = StaggeredVelocityBC(rules=rules, order=order)
    padded = bc.pad_velocity(_random_state(g), g, 0.0, None)
    hh = g.halo
    for d in range(ndim):
        p = np.asarray(padded[d]).copy()
        ghost = [np.zeros(p.shape, bool) for _ in range(ndim)]
        for m in range(ndim):
            idx = np.arange(p.shape[m])
            mask = (idx < hh) | (idx >= p.shape[m] - hh)
            ghost[m] = np.broadcast_to(mask.reshape([-1 if k == m else 1 for k in range(ndim)]), p.shape)
        corner = np.sum(ghost, axis=0) >= 2
        bad = corner | (ghost[d] if not periodic[d] else np.zeros(p.shape, bool))
        p[bad] = np.nan
        ref = _unknown(_lap_interior(padded[d], g, d), g, d)
        got = _unknown(_lap_interior(jnp.asarray(p), g, d), g, d)
        assert bool(jnp.all(jnp.isfinite(got)))
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


# --------------------------------------------------------------------------------------------
# outflow tendency
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["low", "high"])
@pytest.mark.parametrize("order", ORDERS)
def test_outflow_tendency_order(order, side):
    """Orlanski rate -c du/dn of a profile translating out of the domain equals u_t at observed order p."""
    c, t, wk = 0.8, 0.1, 3.0
    sgn = 1.0 if side == "high" else -1.0  # u = F(x - sgn c t) leaves through that side
    hs, errs = [], []
    for n in (16, 32, 64, 128):
        g = _grid((n, 3), (False, True), halo=2)
        out = ConvectiveOutflow(speed=c)
        pair = (Inflow(profile=_poly_profile(0)), out) if side == "high" else (out, Inflow(profile=_poly_profile(0)))
        bc = StaggeredVelocityBC(rules=(pair, (Periodic(), Periodic())), order=order)
        x = g.coordinates("face0")
        u = jnp.sin(wk * (x[..., 0] - sgn * c * t)) * (1.0 + 0.3 * jnp.sin(2.0 * jnp.pi * x[..., 1]))
        v = jnp.asarray(RNG.standard_normal(point_shape(g, "face1")))
        ru, rv = bc.outflow_tendency((u, v), g, t, None)
        i = -1 if side == "high" else 0
        exact = (
            -sgn * c * wk * jnp.cos(wk * (x[i, :, 0] - sgn * c * t)) * (1.0 + 0.3 * jnp.sin(2.0 * jnp.pi * x[i, :, 1]))
        )
        others = jnp.delete(ru, n if side == "high" else 0, axis=0)
        assert float(jnp.max(jnp.abs(others))) == 0.0
        assert float(jnp.max(jnp.abs(rv))) == 0.0
        hs.append(1.0 / n)
        errs.append(float(jnp.max(jnp.abs(ru[i] - exact))))
    # reference_abs: summed one-sided weight magnitudes times c max|u| / h_finest
    sum_w = float(sum(abs(w) for w in fornberg_weights(1, Fraction(0), tuple(Fraction(i) for i in range(order + 1)))))
    assert_convergence_order(
        hs, errs, expected=float(order), reference_abs=c * 1.3 * sum_w / hs[-1], label=f"outflow_tendency{order}_{side}"
    )


# --------------------------------------------------------------------------------------------
# pad, pad_velocity, apply_normal consistency; boundary data
# --------------------------------------------------------------------------------------------


def _inflow_tp(x, t, params):
    """Inflow profile a sin(3 x + y) + t in both components."""
    val = params["a"] * jnp.sin(3.0 * x[..., 0] + x[..., 1]) + t
    return jnp.stack([val, 0.5 * val], axis=-1)


def _mixed_bc(order):
    rules = ((Inflow(profile=_inflow_tp), ConvectiveOutflow(speed=1.0)), (NoSlip((0.2, 0.0)), FreeSlip()))
    return StaggeredVelocityBC(rules=rules, order=order)


@pytest.mark.parametrize("order", ORDERS)
def test_pad_consistent_with_pad_velocity_and_apply_normal(order):
    """Pad of each component equals pad_velocity; its interior is apply_normal; the fill is idempotent."""
    g = _grid((8, 7), (False, False), halo=2)
    bc = _mixed_bc(order)
    params = {"a": 0.7}
    u = _random_state(g)
    pv = bc.pad_velocity(u, g, 0.3, params)
    an = bc.apply_normal(u, g, 0.3, params)
    again = bc.pad_velocity(an, g, 0.3, params)
    for d in range(2):
        f = Field(u[d][..., None], g, FACES[d], ("u",))
        pd = bc.pad(f, 0.3, params)
        np.testing.assert_array_equal(np.asarray(pd[..., 0]), np.asarray(pv[d]))
        np.testing.assert_array_equal(np.asarray(pv[d][2:-2, 2:-2]), np.asarray(an[d]))
        np.testing.assert_array_equal(np.asarray(again[d]), np.asarray(pv[d]))


def test_boundary_data_time_params_and_gradient():
    """Inflow normal face value equals the profile at (x, t, params); d pad / d a passes check_grads (fwd, rev)."""
    g = _grid((6, 5), (False, True), halo=1)
    bc = StaggeredVelocityBC(
        rules=((Inflow(profile=_inflow_tp), ConvectiveOutflow(speed=2.0)), (Periodic(), Periodic())), order=2
    )
    u = _random_state(g)
    au, _ = bc.apply_normal(u, g, 0.4, {"a": 1.3})
    xb = g.coordinates("face0")[0]
    expect = 1.3 * jnp.sin(3.0 * xb[:, 0] + xb[:, 1]) + 0.4
    assert_array_roundoff(au[0], expect, n_ops=4, dtype="float64", label="inflow_normal_face")
    np.testing.assert_array_equal(np.asarray(au[-1]), np.asarray(u[0][-1]))
    check_grads(lambda a: bc.pad_velocity(u, g, 0.4, {"a": a}), (jnp.asarray(1.3),), order=1, modes=("fwd", "rev"))


def test_outflow_tendency_zero_without_outflow_sides():
    """With no ConvectiveOutflow side the Orlanski tendency is identically zero (and on periodic axes)."""
    g = _grid((5, 6), (True, False), halo=1)
    bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (NoSlip((0.0, 0.0)), FreeSlip())), order=2)
    ru, rv = bc.outflow_tendency(_random_state(g), g, 0.0, None)
    assert float(jnp.max(jnp.abs(ru))) == 0.0
    assert float(jnp.max(jnp.abs(rv))) == 0.0


@pytest.mark.parametrize("shape", [(5,), (5, 6, 7)])
def test_dimension_generic_shapes(shape):
    """1D and 3D: padded component d has point_shape(face d) + 2 halo per axis; linear fields are reproduced."""
    ndim = len(shape)
    g = _grid(shape, tuple(False for _ in shape), halo=2)
    rules = tuple((ConvectiveOutflow(speed=1.0), ConvectiveOutflow(speed=1.0)) for _ in shape)
    bc = StaggeredVelocityBC(rules=rules, order=4)
    u = tuple(jnp.sum(g.coordinates(FACES[d]) * jnp.arange(1.0, ndim + 1.0), axis=-1) for d in range(ndim))
    padded = bc.pad_velocity(u, g, 0.0, None)
    # corner ghosts compound one extrapolation per axis: the summed-term scale is max|u| (sum|w|)^ndim with the
    # outermost degree-4 outflow ghost weights (s = -3/2 on the centers 1/2..9/2), the largest of the fill
    w = fornberg_weights(0, Fraction(-3, 2), tuple(Fraction(2 * k + 1, 2) for k in range(5)))
    amp = float(sum(abs(x) for x in w)) ** ndim
    for d in range(ndim):
        assert padded[d].shape == tuple(n + 4 for n in point_shape(g, FACES[d]))
        axes = np.meshgrid(*[_padded_axis(g, d, m) for m in range(ndim)], indexing="ij")
        exact = sum((m + 1.0) * axes[m] for m in range(ndim))
        defect = float(np.max(np.abs(np.asarray(padded[d]) - exact)))
        scale = amp * float(np.max(np.abs(np.asarray(u[d]))))
        assert_roundoff(defect, scale=scale, n_ops=6 * ndim, dtype="float64", label=f"linear_{ndim}d_c{d}")


# --------------------------------------------------------------------------------------------
# scalar boundary condition and uniform twin
# --------------------------------------------------------------------------------------------


def test_uniform_twin_and_scalar_bc_match_ghostbc():
    """uniform_twin keeps shape, bounds and halo; StaggeredScalarBC.pad equals GhostBC.pad on the twin."""
    g = _grid((6, 5), (True, False), halo=2, upper=(2.0, 1.0))
    twin = uniform_twin(g)
    assert isinstance(twin, UniformGrid)
    assert (twin.shape, twin.lower, twin.upper, twin.halo) == (g.shape, g.lower, g.upper, g.halo)
    rules = (
        (Periodic(), Periodic()),
        (Dirichlet(value=lambda x, t, p: jnp.ones((*x.shape[:-1], 1))), Neumann(flux=_flux0)),
    )
    sbc = StaggeredScalarBC(rules=rules, order=4)
    data = jnp.asarray(RNG.standard_normal((6, 5, 1)))
    got = sbc.pad(Field(data, g, "cell", ("T",)), 0.0, None)
    ref = GhostBC(rules=rules, order=4).pad(Field(data, twin, "cell", ("T",)), 0.0, None)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


def _flux0(x, t, params):
    """Zero Neumann flux (one component)."""
    return jnp.zeros((*x.shape[:-1], 1), dtype=x.dtype)


def test_residual_raises_for_both():
    """Ghost family: residual raises NotImplementedError by design for both classes."""
    g = _grid((4, 4), (True, True), halo=1)
    per = ((Periodic(), Periodic()), (Periodic(), Periodic()))
    with pytest.raises(NotImplementedError, match="pad"):
        StaggeredVelocityBC(rules=per, order=2).residual(Field(jnp.zeros((4, 4, 1)), g, "face0", ("u",)), 0.0, None)
    with pytest.raises(NotImplementedError, match="pad"):
        StaggeredScalarBC(rules=per, order=2).residual(Field(jnp.zeros((4, 4, 1)), g, "cell", ("p",)), 0.0, None)


# --------------------------------------------------------------------------------------------
# validation (contract section 2.2 ValueError rules)
# --------------------------------------------------------------------------------------------

_PER = (Periodic(), Periodic())
_WALL = (NoSlip((0.0, 0.0)), NoSlip((0.0, 0.0)))


def _raise_order():
    StaggeredVelocityBC(rules=(_PER, _WALL), order=6)


def _raise_periodic_one_side():
    StaggeredVelocityBC(rules=(_PER, (Periodic(), FreeSlip())), order=2)


def _raise_outflow_speed():
    StaggeredVelocityBC(rules=(_PER, (ConvectiveOutflow(speed=0.0), FreeSlip())), order=2)


def _call(bc, g, method="pad_velocity"):
    getattr(bc, method)(_zeros_state(g), g, 0.0, None)


def _raise_rule_pairs():
    _call(StaggeredVelocityBC(rules=(_PER,), order=2), _grid((4, 4), (True, False)))


def _raise_periodic_on_wall_axis():
    _call(StaggeredVelocityBC(rules=(_PER, _PER), order=2), _grid((4, 4), (True, False)), "apply_normal")


def _raise_wall_on_periodic_axis():
    _call(StaggeredVelocityBC(rules=(_WALL, _WALL), order=2), _grid((4, 4), (True, False)))


def _raise_halo():
    _call(StaggeredVelocityBC(rules=(_PER, _WALL), order=4), _grid((4, 6), (True, False), halo=1))


def _raise_location():
    g = _grid((4, 4), (True, False))
    StaggeredVelocityBC(rules=(_PER, _WALL), order=2).pad(Field(jnp.zeros((4, 4, 1)), g, "cell", ("p",)), 0.0, None)


def _raise_short_axis():
    _call(StaggeredVelocityBC(rules=(_PER, (FreeSlip(), FreeSlip())), order=4), _grid((4, 3), (True, False)))


def _raise_wall_velocity_length():
    _call(StaggeredVelocityBC(rules=(_PER, (NoSlip((0.0,)), FreeSlip())), order=2), _grid((4, 4), (True, False)))


def _raise_component_shape():
    g = _grid((4, 4), (True, False))
    StaggeredVelocityBC(rules=(_PER, _WALL), order=2).outflow_tendency((jnp.zeros((4, 4)),) * 2, g, 0.0, None)


def _raise_scalar_location():
    g = _grid((4, 4), (True, True))
    StaggeredScalarBC(rules=(_PER, _PER), order=2).pad(Field(jnp.zeros((4, 4, 1)), g, "face0", ("p",)), 0.0, None)


def _raise_scalar_ghost_rule():
    StaggeredScalarBC(rules=(_PER, _PER), order=3)


INVALID = {
    "order": (_raise_order, "order"),
    "periodic_one_side": (_raise_periodic_one_side, "both sides"),
    "outflow_speed": (_raise_outflow_speed, "speed"),
    "rule_pairs": (_raise_rule_pairs, "entries"),
    "periodic_on_wall_axis": (_raise_periodic_on_wall_axis, "is False"),
    "wall_on_periodic_axis": (_raise_wall_on_periodic_axis, "is True"),
    "halo": (_raise_halo, "halo"),
    "location": (_raise_location, "location"),
    "short_axis": (_raise_short_axis, "cells"),
    "wall_velocity_length": (_raise_wall_velocity_length, "wall_velocity"),
    "component_shape": (_raise_component_shape, "shape"),
    "scalar_location": (_raise_scalar_location, "cell"),
    "scalar_ghost_rule": (_raise_scalar_ghost_rule, "order"),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Each ValueError rule of contract section 2.2 (plus wall_velocity length and component shapes) raises."""
    fn, match = INVALID[rule]
    with pytest.raises(ValueError, match=match):
        fn()


# --------------------------------------------------------------------------------------------
# jit, vmap, dtype, AD, retracing
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_jit_vmap_eager_agree(dtype):
    """jit, vmap and eager agree for pad_velocity, apply_normal and outflow_tendency; float32 stays float32."""
    g = _grid((8, 7), (False, False), halo=2)
    bc = _mixed_bc(4)
    params = {"a": jnp.asarray(0.7, dtype=dtype)}
    tag = str(np.dtype(dtype))
    batch = tuple(jnp.asarray(RNG.standard_normal((3, *point_shape(g, FACES[d]))), dtype=dtype) for d in range(2))
    for name in ("pad_velocity", "apply_normal", "outflow_tendency"):

        def fn(u, name=name):
            return getattr(bc, name)(u, g, 0.3, params)

        one = tuple(b[1] for b in batch)
        eager = fn(one)
        jitted = jax.jit(fn)(one)
        vm = jax.vmap(fn)(batch)
        for d in range(2):
            assert eager[d].dtype == dtype
            assert jitted[d].dtype == dtype
            assert vm[d].shape == (3, *eager[d].shape)
            assert_array_roundoff(jitted[d], eager[d], n_ops=16, dtype=tag, label=f"jit_{name}_{tag}_{d}")
            assert_array_roundoff(vm[d][1], eager[d], n_ops=16, dtype=tag, label=f"vmap_{name}_{tag}_{d}")


def test_check_grads_state_methods():
    """pad_velocity and outflow_tendency are affine in u: check_grads to order 2 in forward and reverse mode."""
    g = _grid((7, 6), (False, False), halo=2)
    bc = _mixed_bc(4)
    params = {"a": 0.7}
    u = _random_state(g)
    check_grads(jax.jit(lambda w: bc.pad_velocity(w, g, 0.0, params)), (u,), order=2, modes=("fwd", "rev"))
    check_grads(jax.jit(lambda w: bc.outflow_tendency(w, g, 0.0, params)), (u,), order=2, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted pad_velocity calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    g = _grid((6, 5), (True, False), halo=2)
    bc = StaggeredVelocityBC(rules=(_PER, (NoSlip((0.0, 0.0)), FreeSlip())), order=4)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(u):
        return bc.pad_velocity(u, g, 0.0, None)

    jr = jax.jit(run)
    jr(_zeros_state(g))
    jr(_random_state(g))
