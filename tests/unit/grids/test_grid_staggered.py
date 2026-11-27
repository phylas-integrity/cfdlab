"""cfdlab.grids.staggered: StaggeredGrid MAC geometry (criterion P01-C01, staggered-grid part)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import AbstractGrid, Field
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

CONFIGS = [
    pytest.param((7,), (-1.0,), (2.5,), (False,), id="1d-wall"),
    pytest.param((7,), (-1.0,), (2.5,), (True,), id="1d-periodic"),
    pytest.param((6, 5), (0.0, -2.0), (3.0, 1.0), (False, False), id="2d-wall"),
    pytest.param((6, 5), (0.0, -2.0), (3.0, 1.0), (True, False), id="2d-mixed"),
    pytest.param((6, 5), (0.0, -2.0), (3.0, 1.0), (True, True), id="2d-periodic"),
    pytest.param((4, 5, 3), (-1.0, 0.5, 2.0), (1.0, 2.5, 5.0), (False, True, False), id="3d-mixed"),
    pytest.param((4, 5, 3), (-1.0, 0.5, 2.0), (1.0, 2.5, 5.0), (True, True, True), id="3d-periodic"),
]


def _grid(shape, lower, upper, periodic, halo=2):
    return StaggeredGrid(shape=shape, lower=lower, upper=upper, periodic=periodic, halo=halo)


def _volume(lower, upper):
    return float(np.prod([u - lo for lo, u in zip(lower, upper, strict=True)]))


def _npts(shape, periodic, node_axes):
    """Return the expected point shape when the axes in ``node_axes`` carry node points."""
    return tuple(
        n + (1 if (e in node_axes and not p) else 0) for e, (n, p) in enumerate(zip(shape, periodic, strict=True))
    )


@pytest.mark.parametrize(("shape", "lower", "upper", "periodic"), CONFIGS)
def test_cell_volumes_sum_to_domain_volume(shape, lower, upper, periodic):
    """Midpoint-cell partition of the box: sum of cell volumes equals prod(L_d) (exact tiling)."""
    g = _grid(shape, lower, upper, periodic)
    v = _volume(lower, upper)
    assert_roundoff(
        float(jnp.sum(g.measure("cell"))) - v,
        scale=v,
        n_ops=int(np.prod(shape)),
        dtype="float64",
        label=f"cell_volume_sum_{g.ndim}d",
    )


@pytest.mark.parametrize(("shape", "lower", "upper", "periodic"), CONFIGS)
def test_node_and_face_measures_sum(shape, lower, upper, periodic):
    """Dual volumes sum to V; face family d sums to (n_d + 1) V / L_d (wall) or n_d V / L_d (periodic axis d)."""
    g = _grid(shape, lower, upper, periodic)
    v = _volume(lower, upper)
    assert_roundoff(
        float(jnp.sum(g.measure("node"))) - v,
        scale=v,
        n_ops=int(np.prod(_npts(shape, periodic, set(range(g.ndim))))),
        dtype="float64",
        label=f"node_measure_sum_{g.ndim}d",
    )
    for d in range(g.ndim):
        length = upper[d] - lower[d]
        count = shape[d] if periodic[d] else shape[d] + 1
        expected = count * v / length
        assert_roundoff(
            float(jnp.sum(g.measure(f"face{d}"))) - expected,
            scale=expected,
            n_ops=int(np.prod(_npts(shape, periodic, {d}))),
            dtype="float64",
            label=f"face{d}_measure_sum_{g.ndim}d",
        )


def _cell_net(g, a, d):
    """Upper-face minus lower-face of ``a`` along ``d`` per cell, wrapping on periodic axes."""
    if g.periodic[d]:
        return jnp.roll(a, -1, axis=d) - a
    return jnp.diff(a, axis=d)


@pytest.mark.parametrize(("shape", "lower", "upper", "periodic"), CONFIGS)
def test_face_area_closure_per_cell(shape, lower, upper, periodic):
    """Closed surface identity: sum over the faces of a cell of A_f n_f = 0 (Gauss, constant field)."""
    g = _grid(shape, lower, upper, periodic)
    worst, amax = 0.0, 0.0
    for d in range(g.ndim):
        a = g.measure(f"face{d}")
        worst = max(worst, float(jnp.max(jnp.abs(_cell_net(g, a, d)))))
        amax = max(amax, float(jnp.max(a)))
    assert_roundoff(worst, scale=amax, n_ops=2 * g.ndim, dtype="float64", label=f"face_closure_{g.ndim}d")


@pytest.mark.parametrize(("shape", "lower", "upper", "periodic"), CONFIGS)
def test_divergence_theorem_linear_field(shape, lower, upper, periodic):
    """Discrete divergence theorem for F = x: sum_f A_f n_f . x_f = ndim * V_cell, seam face at x + L."""
    g = _grid(shape, lower, upper, periodic)
    total = 0.0 * g.measure("cell")
    scale = 0.0
    for d in range(g.ndim):
        a = g.measure(f"face{d}")
        x = g.coordinates(f"face{d}")[..., d]
        flux = a * x
        if g.periodic[d]:
            # The last cell's upper face is the lower face seen at x + L.
            length = upper[d] - lower[d]
            idx = jnp.arange(shape[d]).reshape([-1 if e == d else 1 for e in range(g.ndim)])
            up = jnp.roll(a * (x + jnp.where(idx == 0, length, 0.0)), -1, axis=d)
            total = total + (up - flux)
        else:
            total = total + jnp.diff(flux, axis=d)
        scale = max(scale, float(jnp.max(jnp.abs(flux))) + float(jnp.max(a)) * (upper[d] - lower[d]))
    expected = g.ndim * g.measure("cell")
    assert_roundoff(
        float(jnp.max(jnp.abs(total - expected))),
        scale=scale,
        n_ops=2 * g.ndim,
        dtype="float64",
        label=f"divergence_theorem_{g.ndim}d",
    )


def test_hand_computed_periodic_1d():
    """Periodic [0, 2] with 4 cells: faces and nodes at 0, .5, 1, 1.5 (upper face is the lower face); dual width h."""
    g = _grid((4,), (0.0,), (2.0,), (True,), halo=1)
    assert g.spacing == (0.5,)
    assert_array_roundoff(
        g.coordinates("face0")[:, 0], [0.0, 0.5, 1.0, 1.5], n_ops=4, dtype="float64", label="hand_face"
    )
    assert_array_roundoff(
        g.coordinates("cell")[:, 0], [0.25, 0.75, 1.25, 1.75], n_ops=4, dtype="float64", label="hand_cell"
    )
    assert_array_roundoff(g.measure("node"), [0.5] * 4, n_ops=2, dtype="float64", label="hand_dual_periodic")


def test_hand_computed_wall_1d():
    """Wall [0, 2] with 4 cells: five nodes and faces, wall duals h/2 (boundary faces carry wall-normal dofs)."""
    g = _grid((4,), (0.0,), (2.0,), (False,), halo=1)
    assert_array_roundoff(
        g.coordinates("face0")[:, 0], [0.0, 0.5, 1.0, 1.5, 2.0], n_ops=4, dtype="float64", label="hand_face_wall"
    )
    assert_array_roundoff(
        g.measure("node"), [0.25, 0.5, 0.5, 0.5, 0.25], n_ops=2, dtype="float64", label="hand_dual_wall"
    )


def test_hand_computed_2d_faces():
    """face0 on [0,2]x[0,3], (2, 3) cells, periodic in x: x at (0, 1), y at centers (.5, 1.5, 2.5), area h_y = 1."""
    g = _grid((2, 3), (0.0, 0.0), (2.0, 3.0), (True, False), halo=1)
    c = g.coordinates("face0")
    assert c.shape == (2, 3, 2)
    assert_array_roundoff(c[:, 0, 0], [0.0, 1.0], n_ops=2, dtype="float64", label="face0_x")
    assert_array_roundoff(c[0, :, 1], [0.5, 1.5, 2.5], n_ops=2, dtype="float64", label="face0_y")
    assert_array_roundoff(g.measure("face0"), np.ones((2, 3)), n_ops=1, dtype="float64", label="face0_area")
    assert g.coordinates("face1").shape == (2, 4, 2)


@pytest.mark.parametrize(("shape", "lower", "upper", "periodic"), CONFIGS)
def test_location_shapes(shape, lower, upper, periodic):
    """Point shapes: cell n_d; node and face{d} n_d + 1 on wall axes, n_d on periodic axes (section 3.3)."""
    g = _grid(shape, lower, upper, periodic)
    nd = g.ndim
    expected = {"cell": shape, "node": _npts(shape, periodic, set(range(nd)))}
    for d in range(nd):
        expected[f"face{d}"] = _npts(shape, periodic, {d})
    for loc, pts in expected.items():
        assert g.coordinates(loc).shape == (*pts, nd)
        assert g.measure(loc).shape == pts


def test_periodic_face_counts():
    """Periodic axes carry n_d faces and nodes, wall axes n_d + 1 (contract section 3.3)."""
    g = _grid((6, 5), (0.0, 0.0), (1.0, 1.0), (True, False))
    assert g.measure("face0").shape == (6, 5)
    assert g.measure("face1").shape == (6, 6)
    assert g.measure("node").shape == (6, 6)
    g2 = _grid((6, 5), (0.0, 0.0), (1.0, 1.0), (False, True))
    assert g2.measure("face0").shape == (7, 5)
    assert g2.measure("face1").shape == (6, 5)
    assert g2.measure("node").shape == (7, 5)


@pytest.mark.parametrize("location", ["particle", "dof", "face1", "face2"])
def test_invalid_location_raises(location):
    """Locations that a 1D grid cannot hold raise ValueError naming the location."""
    g = _grid((5,), (0.0,), (1.0,), (False,))
    with pytest.raises(ValueError, match=location):
        g.coordinates(location)
    with pytest.raises(ValueError, match=location):
        g.measure(location)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"shape": (), "lower": (), "upper": (), "periodic": (), "halo": 1}, r"shape=\(\)"),
        (
            {"shape": (2,) * 4, "lower": (0.0,) * 4, "upper": (1.0,) * 4, "periodic": (False,) * 4, "halo": 1},
            r"shape=\(2, 2, 2, 2\)",
        ),
        (
            {"shape": (4, 4), "lower": (0.0,), "upper": (1.0, 1.0), "periodic": (False,) * 2, "halo": 1},
            r"lower=\(0.0,\)",
        ),
        (
            {"shape": (4, 4), "lower": (0.0, 0.0), "upper": (1.0,), "periodic": (False,) * 2, "halo": 1},
            r"upper=\(1.0,\)",
        ),
        (
            {"shape": (4, 4), "lower": (0.0, 0.0), "upper": (1.0, 1.0), "periodic": (True,), "halo": 1},
            r"periodic=\(True,\)",
        ),
        (
            {"shape": (4, 1), "lower": (0.0, 0.0), "upper": (1.0, 1.0), "periodic": (False,) * 2, "halo": 1},
            r"shape=\(4, 1\)",
        ),
        ({"shape": (4,), "lower": (1.0,), "upper": (1.0,), "periodic": (False,), "halo": 1}, r"upper=\(1.0,\)"),
        ({"shape": (4,), "lower": (0.0,), "upper": (float("inf"),), "periodic": (False,), "halo": 1}, "finite"),
        (
            {"shape": (4,), "lower": (0.0,), "upper": (1.0,), "periodic": (False,), "halo": -1},
            "halo must be >= 0, got -1",
        ),
    ],
)
def test_invalid_config_raises(kwargs, match):
    """Each __check_init__ rule raises ValueError whose message names the offending value."""
    with pytest.raises(ValueError, match=match):
        StaggeredGrid(**kwargs)


def test_coercion_and_interface():
    """Integer bounds become floats, periodic becomes tuple[bool]; the grid satisfies AbstractGrid."""
    g = _grid((4,), (0,), (2,), (True,))
    assert isinstance(g, AbstractGrid)
    assert g.lower == (0.0,)
    assert all(isinstance(x, float) for x in (*g.lower, *g.upper, *g.spacing))
    assert g.periodic == (True,)
    assert g.ndim == 1


def test_grid_has_no_array_leaves_and_field_has_one():
    """A grid is a leafless pytree, so Field(data, grid) flattens to exactly one leaf (section 3)."""
    g = _grid((3, 4), (0.0, 0.0), (1.0, 1.0), (True, False))
    assert jax.tree_util.tree_leaves(g) == []
    f = Field(data=jnp.zeros((3, 4, 1)), domain=g, location="cell", names=("u",))
    assert len(jax.tree_util.tree_leaves(f)) == 1
    assert float(jax.jit(lambda ff: ff.data.sum())(f)) == 0.0


def test_coordinates_jit_eager_agree():
    """Jitted and eager evaluation of coordinates and measure agree bitwise on CPU (pure function of static config)."""
    g = _grid((6, 5), (0.0, -2.0), (3.0, 1.0), (True, False))
    for loc in ("cell", "node", "face0", "face1"):
        eager_c, eager_m = g.coordinates(loc), g.measure(loc)
        jit_c = eqx.filter_jit(lambda gg, loc=loc: gg.coordinates(loc))(g)
        jit_m = eqx.filter_jit(lambda gg, loc=loc: gg.measure(loc))(g)
        assert_array_roundoff(jit_c, eager_c, n_ops=1, dtype="float64", label=f"jit_coords_{loc}")
        assert_array_roundoff(jit_m, eager_m, n_ops=1, dtype="float64", label=f"jit_measure_{loc}")


def test_dtype_follows_default_float():
    """Coordinates and measures use the JAX default float dtype: float64 under x64, float32 without."""
    g = _grid((5, 4), (0.0, 0.0), (1.0, 2.0), (True, False))
    assert g.coordinates("cell").dtype == jnp.float64
    assert g.measure("face0").dtype == jnp.float64
    with jax.enable_x64(False):
        for loc in ("cell", "node", "face0", "face1"):
            assert g.coordinates(loc).dtype == jnp.float32
            assert g.measure(loc).dtype == jnp.float32


def test_vmap_over_batch():
    """Vmap of a function that scales grid coordinates by a batch of scalars keeps the (batch, *pts, ndim) shape."""
    g = _grid((6, 5), (0.0, -2.0), (3.0, 1.0), (True, False))
    out = jax.vmap(lambda s: s * g.coordinates("face0"))(jnp.arange(1.0, 4.0))
    assert out.shape == (3, 6, 5, 2)
    assert_array_roundoff(out[1], 2.0 * g.coordinates("face0"), n_ops=1, dtype="float64", label="vmap_coords")


def test_no_retrace():
    """Repeated calls with the same static grid trace once (eqx.debug.assert_max_traces)."""
    g = _grid((6, 5), (0.0, -2.0), (3.0, 1.0), (True, False))

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(x):
        return x + g.coordinates("cell")[..., 0] + g.measure("cell")

    jf = jax.jit(f)
    x = jnp.zeros((6, 5))
    jf(x)
    jf(x + 1.0)
    jf(x + 2.0)
