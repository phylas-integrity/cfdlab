"""cfdlab.spectral.channel: FourierChebyshevGrid and PoiseuilleChannel (unit tier, section 9).

Laws checked: the periodic-x, Chebyshev Gauss-Lobatto-y tensor grid (Trefethen 2000, ch. 6) with node
measures ``(L_x / n_x)`` times Clenshaw-Curtis weights, exact for polynomials of degree ``n_y`` in y
and for the periodic trapezoid rule in x; plane Poiseuille flow ``nu u'' = dpdx``, ``u(+-1) = 0``, whose
exact solution ``u = dpdx (y^2 - 1) / (2 nu)`` is a quadratic and is reproduced by Chebyshev
collocation at round-off (forward-error bound, Higham 2002, Thm 7.4); plus the D4 unit-test
checklist. No reference-registry key is used (all values derived).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractGrid
from cfdlab.grids.chebyshev import ChebyshevGrid
from cfdlab.linalg.dense import DenseLU
from cfdlab.spectral.channel import FourierChebyshevGrid, PoiseuilleChannel
from cfdlab.spectral.chebyshev import ChebyshevDirichletProblem
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def test_grid_hand_values():
    """Hand values for nx = 4, ny = 2, L_x = 2: x = 0, 1/2, 1, 3/2; y = -1, 0, 1; measure (1/2) (1/3, 4/3, 1/3)."""
    g = FourierChebyshevGrid(4, 2, 2)
    assert isinstance(g, AbstractGrid)
    assert g.shape == (4, 2)
    assert g.halo == 0
    assert g.ndim == 2
    assert g.length_x == 2.0
    xy = g.coordinates("node")
    assert xy.shape == (4, 3, 2)
    expected_x = np.broadcast_to(np.array([0.0, 0.5, 1.0, 1.5])[:, None], (4, 3))
    expected_y = np.broadcast_to(np.array([-1.0, 0.0, 1.0])[None, :], (4, 3))
    assert_array_roundoff(xy[..., 0], expected_x, n_ops=2, dtype="float64", label="fc_grid_x")
    assert_array_roundoff(xy[..., 1], expected_y, n_ops=2, dtype="float64", label="fc_grid_y")
    w = g.measure("node")
    assert w.shape == (4, 3)
    expected_w = np.broadcast_to(0.5 * np.array([1 / 3, 4 / 3, 1 / 3])[None, :], (4, 3))
    assert_array_roundoff(w, expected_w, n_ops=8, dtype="float64", label="fc_grid_measure")


@pytest.mark.parametrize(("nx", "ny", "lx"), [(4, 2, 1.0), (8, 7, 3.0), (16, 16, 2 * np.pi)])
def test_measure_integrates_exactly(nx, ny, lx):
    """Clenshaw-Curtis in y (degree ny) times the periodic trapezoid rule in x: area, int y^2, int cos^2(2 pi x / L)."""
    g = FourierChebyshevGrid(nx, ny, lx)
    w = g.measure("node")
    xy = g.coordinates("node")
    x, y = xy[..., 0], xy[..., 1]
    n_ops = 2 * nx * (ny + 1)
    assert_roundoff(float(jnp.sum(w) - 2 * lx), scale=2 * lx, n_ops=n_ops, dtype="float64", label="fc_area")
    assert_roundoff(
        float(jnp.sum(w * y**2) - 2 * lx / 3), scale=2 * lx / 3, n_ops=n_ops, dtype="float64", label="fc_int_y2"
    )
    c2 = jnp.cos(2 * jnp.pi * x / lx) ** 2
    assert_roundoff(float(jnp.sum(w * c2) - lx), scale=lx, n_ops=4 * n_ops, dtype="float64", label="fc_int_cos2")


def test_wall_grid_is_chebyshev_factor():
    """wall_grid() is ChebyshevGrid((ny,), (-1,), (1,)); its nodes are the y coordinates bitwise."""
    g = FourierChebyshevGrid(6, 5, 1.5)
    wall = g.wall_grid()
    assert isinstance(wall, ChebyshevGrid)
    assert wall.shape == (5,)
    assert wall.lower == (-1.0,)
    assert wall.upper == (1.0,)
    y = wall.coordinates("node")[:, 0]
    xy = g.coordinates("node")
    assert jnp.array_equal(xy[..., 1], jnp.broadcast_to(y[None, :], (6, 6)))
    assert jnp.array_equal(g.measure("node")[2], (1.5 / 6) * wall.measure("node"))


def test_grid_has_no_array_leaves():
    """All arrays are built on demand from static configuration, so the grid flattens to no leaves."""
    assert jax.tree.leaves(FourierChebyshevGrid(4, 3, 1.0)) == []
    assert jax.tree.leaves(PoiseuilleChannel(FourierChebyshevGrid(4, 3, 1.0), 0.5)) == []


def test_unsupported_location_raises():
    """The grid holds 'node' points only."""
    with pytest.raises(ValueError, match="node"):
        FourierChebyshevGrid(4, 2, 1.0).coordinates("cell")
    with pytest.raises(ValueError, match="node"):
        FourierChebyshevGrid(4, 2, 1.0).measure("face0")


@pytest.mark.parametrize(
    ("build", "field"),
    [
        (lambda: FourierChebyshevGrid(5, 4, 1.0), "nx"),
        (lambda: FourierChebyshevGrid(2, 4, 1.0), "nx"),
        (lambda: FourierChebyshevGrid(4, 1, 1.0), "ny"),
        (lambda: FourierChebyshevGrid(4, 4, 0.0), "length_x"),
        (lambda: PoiseuilleChannel(FourierChebyshevGrid(4, 4, 1.0), 0.0), "nu"),
    ],
    ids=["nx_odd", "nx_small", "ny_small", "length_x", "nu"],
)
def test_invalid_config_raises(build, field):
    """Section 2.2 rules: nx odd or < 4; ny < 2; length_x <= 0; Poiseuille nu <= 0."""
    with pytest.raises(ValueError, match=field):
        build()


def _exact(y, dpdx, nu):
    return dpdx * (y**2 - 1.0) / (2.0 * nu)


@pytest.mark.parametrize("ny", [4, 8, 16, 32])
def test_poiseuille_exact(ny):
    """Exact Poiseuille u = dpdx (y^2 - 1) / (2 nu) at round-off.

    Forward-error scale ||A^-1||_inf max(|A||u| + |b|) (Higham 2002, Thm 7.4), n_ops ny + 1.
    """
    nu, dpdx = 0.37, -1.3
    g = FourierChebyshevGrid(8, ny, 2.0)
    got = np.asarray(PoiseuilleChannel(g, nu).solve(dpdx, DenseLU(throw=True)))
    assert got.shape == (8, ny + 1)
    y = np.asarray(g.wall_grid().coordinates("node")[:, 0])
    u = _exact(y, dpdx, nu)
    a = np.asarray(ChebyshevDirichletProblem(g.wall_grid()).operator(jnp.float64).as_matrix())
    bi = np.full(ny - 1, dpdx / nu)
    scale = float(np.max(np.abs(np.linalg.inv(a)).sum(axis=1)) * np.max(np.abs(a) @ np.abs(u[1:-1]) + np.abs(bi)))
    assert_roundoff(
        float(np.max(np.abs(got - u[None, :]))), scale=scale, n_ops=ny + 1, dtype="float64", label=f"poiseuille_N{ny}"
    )
    assert np.array_equal(got, np.broadcast_to(got[0], got.shape))
    assert np.all(got[:, [0, -1]] == 0.0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poiseuille_dtype_and_jit_equals_eager(dtype):
    """float32 forcing stays float32, float64 stays float64; jit and eager agree at round-off."""
    ch = PoiseuilleChannel(FourierChebyshevGrid(4, 8, 1.0), 0.5)
    dpdx = jnp.asarray(-2.0, dtype=dtype)
    eager = ch.solve(dpdx, DenseLU(throw=True))
    jitted = jax.jit(lambda d: ch.solve(d, DenseLU(throw=True)))(dpdx)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=9, dtype=dtype, label="poiseuille_jit_eager")


def test_poiseuille_vmap():
    """Batching by jax.vmap over the forcing equals per-sample solves (the solution is linear in dpdx)."""
    ch = PoiseuilleChannel(FourierChebyshevGrid(4, 6, 1.0), 0.8)
    ds = jnp.array([-1.0, 0.5, 2.0])
    got = jax.vmap(lambda d: ch.solve(d, DenseLU(throw=True)))(ds)
    ref = jnp.stack([ch.solve(d, DenseLU(throw=True)) for d in ds])
    assert got.shape == (3, 4, 7)
    assert_array_roundoff(got, ref, n_ops=7, dtype="float64", label="poiseuille_vmap")


def test_poiseuille_check_grads():
    """vjp_implicit and jvp w.r.t. the forcing through the injected solver (check_grads fwd and rev)."""
    ch = PoiseuilleChannel(FourierChebyshevGrid(4, 6, 1.0), 0.8)
    fn = jax.jit(lambda d: ch.solve(d, DenseLU(throw=True)))
    check_grads(fn, (jnp.asarray(-1.5),), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    ch = PoiseuilleChannel(FourierChebyshevGrid(4, 6, 1.0), 0.8)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(d):
        return ch.solve(d, DenseLU(throw=True)), ch.grid.measure("node")

    for d in (-1.0, 0.5, 2.0):
        f(jnp.asarray(d))
