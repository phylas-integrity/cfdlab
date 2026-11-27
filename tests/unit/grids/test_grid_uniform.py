"""cfdlab.grids.uniform: UniformGrid geometry (criterion P01-C01, uniform-grid part)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import AbstractGrid, Field
from cfdlab.grids._tensor import check_location, tensor_coordinates, tensor_measure
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

CONFIGS = [
    pytest.param((7,), (-1.0,), (2.5,), id="1d"),
    pytest.param((6, 5), (0.0, -2.0), (3.0, 1.0), id="2d"),
    pytest.param((4, 5, 3), (-1.0, 0.5, 2.0), (1.0, 2.5, 5.0), id="3d"),
]


def _grid(shape, lower, upper, halo=2):
    return UniformGrid(shape=shape, lower=lower, upper=upper, halo=halo)


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_cell_volumes_sum_to_domain_volume(shape, lower, upper):
    """Midpoint-cell partition of the box: sum of cell volumes equals prod(L_d) (exact tiling)."""
    g = _grid(shape, lower, upper)
    v = g.volume
    ncell = int(np.prod(shape))
    assert_roundoff(
        float(jnp.sum(g.measure("cell"))) - v, scale=v, n_ops=ncell, dtype="float64", label=f"cell_volume_sum_{g.ndim}d"
    )


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_node_and_face_measures_sum(shape, lower, upper):
    """Dual volumes sum to V; face family d sums to (n_d + 1) V / L_d on wall axes."""
    g = _grid(shape, lower, upper)
    v = g.volume
    npts = int(np.prod([n + 1 for n in shape]))
    assert_roundoff(
        float(jnp.sum(g.measure("node"))) - v, scale=v, n_ops=npts, dtype="float64", label=f"node_measure_sum_{g.ndim}d"
    )
    for d in range(g.ndim):
        length = upper[d] - lower[d]
        expected = (shape[d] + 1) * v / length
        got = float(jnp.sum(g.measure(f"face{d}")))
        assert_roundoff(
            got - expected, scale=expected, n_ops=npts, dtype="float64", label=f"face{d}_measure_sum_{g.ndim}d"
        )


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_face_area_closure_per_cell(shape, lower, upper):
    """Closed surface identity: sum over the faces of a cell of A_f n_f = 0 (Gauss, constant field)."""
    g = _grid(shape, lower, upper)
    worst, amax = 0.0, 0.0
    for d in range(g.ndim):
        a = g.measure(f"face{d}")
        net = jnp.diff(a, axis=d)  # (+A at the upper face) + (-A at the lower face), normal e_d
        worst = max(worst, float(jnp.max(jnp.abs(net))))
        amax = max(amax, float(jnp.max(a)))
    assert_roundoff(worst, scale=amax, n_ops=2 * g.ndim, dtype="float64", label=f"face_closure_{g.ndim}d")


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_divergence_theorem_linear_field(shape, lower, upper):
    """Discrete divergence theorem for F = x: sum_f A_f n_f . x_f = ndim * V_cell on every cell."""
    g = _grid(shape, lower, upper)
    total = 0.0 * g.measure("cell")
    for d in range(g.ndim):
        flux = g.measure(f"face{d}") * g.coordinates(f"face{d}")[..., d]
        total = total + jnp.diff(flux, axis=d)
    expected = g.ndim * g.measure("cell")
    scale = float(jnp.max(jnp.abs(g.measure("face0") * g.coordinates("face0")[..., 0])))
    assert_roundoff(
        float(jnp.max(jnp.abs(total - expected))),
        scale=scale,
        n_ops=2 * g.ndim,
        dtype="float64",
        label=f"divergence_theorem_{g.ndim}d",
    )


def test_hand_computed_1d():
    """Cell centers lower + (i + 1/2) h and nodes lower + i h on [0, 2] with 4 cells (definition)."""
    g = _grid((4,), (0.0,), (2.0,), halo=1)
    assert g.spacing == (0.5,)
    assert g.volume == 2.0
    assert_array_roundoff(
        g.coordinates("cell")[:, 0], [0.25, 0.75, 1.25, 1.75], n_ops=4, dtype="float64", label="hand_cell"
    )
    assert_array_roundoff(
        g.coordinates("node")[:, 0], [0.0, 0.5, 1.0, 1.5, 2.0], n_ops=4, dtype="float64", label="hand_node"
    )
    assert_array_roundoff(g.measure("node"), [0.25, 0.5, 0.5, 0.5, 0.25], n_ops=2, dtype="float64", label="hand_dual")


def test_hand_computed_2d_faces():
    """face0 on [0,2]x[0,3] with (2, 3) cells: x at nodes (0,1,2), y at centers (.5,1.5,2.5), area = h_y = 1."""
    g = _grid((2, 3), (0.0, 0.0), (2.0, 3.0), halo=1)
    c = g.coordinates("face0")
    assert c.shape == (3, 3, 2)
    assert_array_roundoff(c[:, 0, 0], [0.0, 1.0, 2.0], n_ops=2, dtype="float64", label="face0_x")
    assert_array_roundoff(c[0, :, 1], [0.5, 1.5, 2.5], n_ops=2, dtype="float64", label="face0_y")
    assert_array_roundoff(g.measure("face0"), np.ones((3, 3)), n_ops=1, dtype="float64", label="face0_area")


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_location_shapes(shape, lower, upper):
    """Point shapes: cell n_d, node n_d + 1, face{d} n_d + 1 along d and n_e elsewhere (section 3 table)."""
    g = _grid(shape, lower, upper)
    nd = g.ndim
    expected = {"cell": shape, "node": tuple(n + 1 for n in shape)}
    for d in range(nd):
        expected[f"face{d}"] = tuple(n + 1 if e == d else n for e, n in enumerate(shape))
    for loc, pts in expected.items():
        assert g.coordinates(loc).shape == (*pts, nd)
        assert g.measure(loc).shape == pts


@pytest.mark.parametrize("location", ["particle", "dof", "face1", "face2"])
def test_invalid_location_raises(location):
    """Locations that a 1D grid cannot hold raise ValueError naming the location."""
    g = _grid((5,), (0.0,), (1.0,))
    with pytest.raises(ValueError, match=location):
        g.coordinates(location)
    with pytest.raises(ValueError, match=location):
        g.measure(location)
    with pytest.raises(ValueError, match=location):
        check_location(location, 1)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"shape": (), "lower": (), "upper": (), "halo": 1}, r"shape=\(\)"),
        ({"shape": (2, 2, 2, 2), "lower": (0.0,) * 4, "upper": (1.0,) * 4, "halo": 1}, r"shape=\(2, 2, 2, 2\)"),
        ({"shape": (4, 4), "lower": (0.0,), "upper": (1.0, 1.0), "halo": 1}, r"lower=\(0.0,\)"),
        ({"shape": (4, 4), "lower": (0.0, 0.0), "upper": (1.0,), "halo": 1}, r"upper=\(1.0,\)"),
        ({"shape": (4, 0), "lower": (0.0, 0.0), "upper": (1.0, 1.0), "halo": 1}, r"shape=\(4, 0\)"),
        ({"shape": (4,), "lower": (1.0,), "upper": (1.0,), "halo": 1}, r"upper=\(1.0,\)"),
        ({"shape": (4,), "lower": (2.0,), "upper": (1.0,), "halo": 1}, r"lower=\(2.0,\)"),
        ({"shape": (4,), "lower": (0.0,), "upper": (float("inf"),), "halo": 1}, "finite"),
        ({"shape": (4,), "lower": (0.0,), "upper": (1.0,), "halo": -1}, "halo must be >= 0, got -1"),
    ],
)
def test_invalid_config_raises(kwargs, match):
    """Each __check_init__ rule raises ValueError whose message names the offending value."""
    with pytest.raises(ValueError, match=match):
        UniformGrid(**kwargs)


def test_int_bounds_coerced_to_float():
    """Integer bounds are accepted and stored as floats (static tuple[float, ...])."""
    g = _grid((4,), (0,), (2,))
    assert g.lower == (0.0,)
    assert all(isinstance(x, float) for x in (*g.lower, *g.upper, *g.spacing))


def test_d4_example_constructor():
    """The D4 convergence example constructor and spacing work as written (TESTING_STANDARDS)."""
    n = 32
    g = UniformGrid(shape=(n,), lower=(0.0,), upper=(2 * jnp.pi,), halo=2)
    assert isinstance(g, AbstractGrid)
    assert g.ndim == 1
    assert_roundoff(float(g.spacing[0]) - 2 * np.pi / n, scale=1.0, n_ops=2, dtype="float64", label="d4_spacing")


def test_grid_has_no_array_leaves_and_field_has_one():
    """A grid is a leafless pytree, so Field(data, grid) flattens to exactly one leaf (section 3)."""
    g = _grid((3, 4), (0.0, 0.0), (1.0, 1.0))
    assert jax.tree_util.tree_leaves(g) == []
    f = Field(data=jnp.zeros((3, 4, 1)), domain=g, location="cell", names=("u",))
    assert len(jax.tree_util.tree_leaves(f)) == 1
    out = jax.jit(lambda ff: ff.data.sum())(f)
    assert float(out) == 0.0


def test_coordinates_jit_eager_agree():
    """Jitted and eager evaluation of coordinates and measure agree bitwise on CPU (pure function of static config)."""
    g = _grid((6, 5), (0.0, -2.0), (3.0, 1.0))
    for loc in ("cell", "node", "face0", "face1"):
        eager_c, eager_m = g.coordinates(loc), g.measure(loc)
        jit_c = eqx.filter_jit(lambda gg, loc=loc: gg.coordinates(loc))(g)
        jit_m = eqx.filter_jit(lambda gg, loc=loc: gg.measure(loc))(g)
        assert_array_roundoff(jit_c, eager_c, n_ops=1, dtype="float64", label=f"jit_coords_{loc}")
        assert_array_roundoff(jit_m, eager_m, n_ops=1, dtype="float64", label=f"jit_measure_{loc}")


def test_dtype_follows_default_float():
    """Coordinates and measures use the JAX default float dtype: float64 under x64, float32 without."""
    g = _grid((5, 4), (0.0, 0.0), (1.0, 2.0))
    assert g.coordinates("cell").dtype == jnp.float64
    assert g.measure("face0").dtype == jnp.float64
    with jax.enable_x64(False):
        assert g.coordinates("cell").dtype == jnp.float32
        assert g.coordinates("face1").dtype == jnp.float32
        assert g.measure("node").dtype == jnp.float32
        assert g.measure("cell").dtype == jnp.float32
        # values in the working precision: x_i = lo + h i evaluated in float32 (2 ops) vs the float64 reference
        g32 = _grid((5, 4), (0.0, -1.0), (1.0, 2.0))
        c32 = g32.coordinates("cell")
        n32 = g32.coordinates("node")
        m32 = g32.measure("cell")
    g64 = _grid((5, 4), (0.0, -1.0), (1.0, 2.0))
    assert_array_roundoff(c32, g64.coordinates("cell"), n_ops=3, dtype="float32", label="grid_f32_cell_coords")
    assert_array_roundoff(n32, g64.coordinates("node"), n_ops=3, dtype="float32", label="grid_f32_node_coords")
    assert_array_roundoff(m32, g64.measure("cell"), n_ops=3, dtype="float32", label="grid_f32_cell_volume")


def test_vmap_over_batch():
    """Vmap of a function that scales grid coordinates by a batch of scalars keeps the (batch, *pts, ndim) shape."""
    g = _grid((6, 5), (0.0, -2.0), (3.0, 1.0))
    scales = jnp.arange(1.0, 4.0)
    out = jax.vmap(lambda s: s * g.coordinates("cell"))(scales)
    assert out.shape == (3, 6, 5, 2)
    assert_array_roundoff(out[1], 2.0 * g.coordinates("cell"), n_ops=1, dtype="float64", label="vmap_coords")


def test_no_retrace():
    """Repeated calls with the same static grid trace once (eqx.debug.assert_max_traces)."""
    g = _grid((6, 5), (0.0, -2.0), (3.0, 1.0))

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(x):
        return x + g.coordinates("cell")[..., 0] + g.measure("cell")

    jf = jax.jit(f)
    x = jnp.zeros((6, 5))
    jf(x)
    jf(x + 1.0)
    jf(x + 2.0)


def test_tensor_helpers_length_mismatch_raises():
    """tensor_coordinates and tensor_measure reject inconsistent tuple lengths with ValueError."""
    nodes = (jnp.linspace(0.0, 1.0, 5),)
    centers = (jnp.linspace(0.125, 0.875, 4),)
    with pytest.raises(ValueError, match="equal length"):
        tensor_coordinates(nodes, centers, "cell", (False, False))
    with pytest.raises(ValueError, match="equal length"):
        tensor_measure(nodes, "cell", (False, False))


def test_tensor_helpers_periodic_axis():
    """Periodic axes drop the duplicated node: n points, cyclic dual widths 0.5 (h_i + h_{i-1}) summing to L."""
    nodes_np = np.array([0.0, 0.25, 0.75, 1.25, 2.0])  # non-uniform so the cyclic weights are distinguishable
    centers_np = 0.5 * (nodes_np[:-1] + nodes_np[1:])
    nodes, centers = (jnp.asarray(nodes_np),), (jnp.asarray(centers_np),)
    w = np.diff(nodes_np)
    dual_expected = 0.5 * (w + np.roll(w, 1))  # cyclic: point 0 averages the last and first cells
    node_c = tensor_coordinates(nodes, centers, "node", (True,))
    face_c = tensor_coordinates(nodes, centers, "face0", (True,))
    cell_c = tensor_coordinates(nodes, centers, "cell", (True,))
    assert node_c.shape == face_c.shape == cell_c.shape == (4, 1)
    assert_array_roundoff(node_c[:, 0], nodes_np[:-1], n_ops=1, dtype="float64", label="periodic_node_coords")
    assert_array_roundoff(face_c[:, 0], nodes_np[:-1], n_ops=1, dtype="float64", label="periodic_face0_coords")
    assert_array_roundoff(cell_c[:, 0], centers_np, n_ops=1, dtype="float64", label="periodic_cell_coords")
    dual = tensor_measure(nodes, "node", (True,))
    assert dual.shape == (4,)
    assert_array_roundoff(dual, dual_expected, n_ops=2, dtype="float64", label="periodic_dual_widths")
    assert_roundoff(float(jnp.sum(dual)) - 2.0, scale=2.0, n_ops=4, dtype="float64", label="periodic_dual_sum")
    assert_array_roundoff(tensor_measure(nodes, "cell", (True,)), w, n_ops=1, dtype="float64", label="periodic_cell_w")
    assert_array_roundoff(
        tensor_measure(nodes, "face0", (True,)), np.ones(4), n_ops=1, dtype="float64", label="periodic_face0_unit"
    )


def test_tensor_helpers_mixed_periodic_and_wall_axes():
    """2D, axis 0 periodic (n0 points) and axis 1 wall (n1 + 1 points): shapes, values and measures per location."""
    x_np = np.array([0.0, 0.5, 1.5, 2.0])  # n0 = 3 cells
    y_np = np.array([-1.0, 0.0, 1.0, 3.0, 4.0])  # n1 = 4 cells
    xc_np, yc_np = 0.5 * (x_np[:-1] + x_np[1:]), 0.5 * (y_np[:-1] + y_np[1:])
    nodes = (jnp.asarray(x_np), jnp.asarray(y_np))
    centers = (jnp.asarray(xc_np), jnp.asarray(yc_np))
    per = (True, False)
    wx, wy = np.diff(x_np), np.diff(y_np)
    dual_x = 0.5 * (wx + np.roll(wx, 1))
    dual_y = np.concatenate([[0.5 * wy[0]], 0.5 * (wy[:-1] + wy[1:]), [0.5 * wy[-1]]])
    node_c = tensor_coordinates(nodes, centers, "node", per)
    assert node_c.shape == (3, 5, 2)
    assert_array_roundoff(node_c[:, 0, 0], x_np[:-1], n_ops=1, dtype="float64", label="mixed_node_x")
    assert_array_roundoff(node_c[0, :, 1], y_np, n_ops=1, dtype="float64", label="mixed_node_y")
    f0 = tensor_coordinates(nodes, centers, "face0", per)  # nodes along x (periodic), centers along y
    assert f0.shape == (3, 4, 2)
    assert_array_roundoff(f0[:, 0, 0], x_np[:-1], n_ops=1, dtype="float64", label="mixed_face0_x")
    assert_array_roundoff(f0[0, :, 1], yc_np, n_ops=1, dtype="float64", label="mixed_face0_y")
    f1 = tensor_coordinates(nodes, centers, "face1", per)  # centers along x, nodes along y (wall)
    assert f1.shape == (3, 5, 2)
    assert_array_roundoff(f1[:, 0, 0], xc_np, n_ops=1, dtype="float64", label="mixed_face1_x")
    assert_array_roundoff(f1[0, :, 1], y_np, n_ops=1, dtype="float64", label="mixed_face1_y")
    cell_c = tensor_coordinates(nodes, centers, "cell", per)
    assert cell_c.shape == (3, 4, 2)
    assert_array_roundoff(cell_c[:, 0, 0], xc_np, n_ops=1, dtype="float64", label="mixed_cell_x")
    dual = tensor_measure(nodes, "node", per)
    assert dual.shape == (3, 5)
    assert_array_roundoff(dual, np.outer(dual_x, dual_y), n_ops=2, dtype="float64", label="mixed_dual")
    assert_roundoff(float(jnp.sum(dual)) - 2.0 * 5.0, scale=10.0, n_ops=15, dtype="float64", label="mixed_dual_sum")
    cell_m = tensor_measure(nodes, "cell", per)
    assert cell_m.shape == (3, 4)
    assert_array_roundoff(cell_m, np.outer(wx, wy), n_ops=1, dtype="float64", label="mixed_cell_measure")
    a0 = tensor_measure(nodes, "face0", per)  # area = product of widths over e != 0: wall-axis cell widths
    assert a0.shape == (3, 4)
    assert_array_roundoff(a0, np.outer(np.ones(3), wy), n_ops=1, dtype="float64", label="mixed_face0_area")
    a1 = tensor_measure(nodes, "face1", per)  # area = x cell widths, one per wall-axis node
    assert a1.shape == (3, 5)
    assert_array_roundoff(a1, np.outer(wx, np.ones(5)), n_ops=1, dtype="float64", label="mixed_face1_area")


def test_check_location_returns_face_axis():
    """check_location returns the face normal axis for face{d}, None for cell and node."""
    assert check_location("cell", 2) is None
    assert check_location("node", 2) is None
    assert check_location("face0", 2) == 0
    assert check_location("face1", 2) == 1
    with pytest.raises(ValueError, match="face2"):
        check_location("face2", 2)
