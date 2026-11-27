"""cfdlab.grids.chebyshev: ChebyshevGrid geometry (criterion P01-C01, Chebyshev-grid part)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import AbstractGrid, Field
from cfdlab.grids.chebyshev import ChebyshevGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

CONFIGS = [
    pytest.param((7,), (-1.0,), (2.5,), id="1d"),
    pytest.param((6, 5), (0.0, -2.0), (3.0, 1.0), id="2d"),
    pytest.param((4, 5, 3), (-1.0, 0.5, 2.0), (1.0, 2.5, 5.0), id="3d"),
]


def _grid(shape, lower, upper):
    return ChebyshevGrid(shape=shape, lower=lower, upper=upper)


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_cell_volumes_sum_to_domain_volume(shape, lower, upper):
    """Midpoint-cell partition of the box: node differences telescope, sum of cell volumes equals prod(L_d)."""
    g = _grid(shape, lower, upper)
    v = float(np.prod(np.asarray(upper) - np.asarray(lower)))
    assert_roundoff(
        float(jnp.sum(g.measure("cell"))) - v,
        scale=v,
        n_ops=int(np.prod(shape)),
        dtype="float64",
        label=f"cheb_cell_volume_sum_{g.ndim}d",
    )


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_node_and_face_measures_sum(shape, lower, upper):
    """Clenshaw-Curtis dual volumes sum to V; face family d sums to (N_d + 1) V / L_d (product of cell widths)."""
    g = _grid(shape, lower, upper)
    length = np.asarray(upper) - np.asarray(lower)
    v = float(np.prod(length))
    npts = int(np.prod([n + 1 for n in shape]))
    assert_roundoff(
        float(jnp.sum(g.measure("node"))) - v, scale=v, n_ops=npts, dtype="float64", label=f"cheb_node_sum_{g.ndim}d"
    )
    for d in range(g.ndim):
        expected = (shape[d] + 1) * v / float(length[d])
        got = float(jnp.sum(g.measure(f"face{d}")))
        assert_roundoff(
            got - expected, scale=expected, n_ops=npts, dtype="float64", label=f"cheb_face{d}_sum_{g.ndim}d"
        )


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_face_area_closure_per_cell(shape, lower, upper):
    """Closed surface identity: sum over the faces of a cell of A_f n_f = 0 (Gauss, constant field)."""
    g = _grid(shape, lower, upper)
    worst, amax = 0.0, 0.0
    for d in range(g.ndim):
        a = g.measure(f"face{d}")
        worst = max(worst, float(jnp.max(jnp.abs(jnp.diff(a, axis=d)))))
        amax = max(amax, float(jnp.max(a)))
    assert_roundoff(worst, scale=amax, n_ops=2 * g.ndim, dtype="float64", label=f"cheb_face_closure_{g.ndim}d")


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_divergence_theorem_linear_field(shape, lower, upper):
    """Discrete divergence theorem for F = x on nonuniform nodes: sum_f A_f n_f . x_f = ndim * V_cell."""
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
        label=f"cheb_divergence_theorem_{g.ndim}d",
    )


@pytest.mark.parametrize("n", [2, 3, 4, 7, 16, 32])
def test_nodes_antisymmetric_and_endpoints_exact(n):
    """Sine-form Gauss-Lobatto nodes (Trefethen 2000, ch. 6): x_j = -x_{N-j} bitwise, endpoints exactly +-1."""
    x = np.asarray(_grid((n,), (-1.0,), (1.0,)).coordinates("node")[:, 0])
    assert x.shape == (n + 1,)
    assert x[0] == -1.0
    assert x[-1] == 1.0
    assert np.array_equal(x, -x[::-1])
    assert np.all(np.diff(x) > 0.0)
    expected = np.cos(np.pi * np.arange(n, -1, -1) / n)
    assert_array_roundoff(x, expected, n_ops=n, dtype="float64", label=f"cheb_nodes_vs_cos_N{n}")


@pytest.mark.parametrize(("lo", "hi"), [(0.0, 2.0), (-3.0, 0.7), (1.0, 1.0 + 1e-3)])
def test_mapped_endpoints_exact(lo, hi):
    """The affine map keeps the endpoints exact on non-unit bounds (convex-combination form)."""
    x = np.asarray(_grid((9,), (lo,), (hi,)).coordinates("node")[:, 0])
    assert x[0] == lo
    assert x[-1] == hi


@pytest.mark.parametrize("n", [4, 5, 8, 11, 16, 24, 32])
def test_clenshaw_curtis_weights(n):
    """Clenshaw-Curtis (Waldvogel 2006) weights: positive, sum to V, exact for x^k, k <= N (k <= N+1 for even N)."""
    g = _grid((n,), (-1.0,), (1.0,))
    w = np.asarray(g.measure("node"))
    x = np.asarray(g.coordinates("node")[:, 0])
    assert w.shape == (n + 1,)
    assert np.all(w > 0.0)
    assert_roundoff(float(w.sum()) - 2.0, scale=2.0, n_ops=n + 1, dtype="float64", label=f"cc_sum_N{n}")
    kmax = n + 1 if n % 2 == 0 else n
    for k in range(kmax + 1):
        exact = 0.0 if k % 2 else 2.0 / (k + 1)
        assert_roundoff(
            float(w @ x**k) - exact, scale=2.0, n_ops=n + 1, dtype="float64", label=f"cc_monomial_N{n}_k{k}"
        )


def test_clenshaw_curtis_hand_computed_n2():
    """Clenshaw-Curtis on N = 2 is the Simpson rule on [-1, 1]: weights (1/3, 4/3, 1/3)."""
    g = _grid((2,), (-1.0,), (1.0,))
    assert_array_roundoff(
        g.measure("node"), [1 / 3, 4 / 3, 1 / 3], n_ops=3, dtype="float64", label="cc_simpson_weights"
    )
    assert_array_roundoff(
        g.coordinates("node")[:, 0], [-1.0, 0.0, 1.0], n_ops=2, dtype="float64", label="cheb_n2_nodes"
    )


def test_clenshaw_curtis_mapped_monomials():
    """On [0, 2] the weights integrate x^k exactly: int_0^2 x^k = 2^(k+1)/(k+1), k <= N."""
    n = 12
    g = _grid((n,), (0.0,), (2.0,))
    w = np.asarray(g.measure("node"))
    x = np.asarray(g.coordinates("node")[:, 0])
    for k in range(n + 1):
        assert_roundoff(
            float(w @ x**k) - 2.0 ** (k + 1) / (k + 1),
            scale=2.0 ** (k + 1),
            n_ops=n + 1,
            dtype="float64",
            label=f"cc_mapped_k{k}",
        )


def test_tensor_cc_integrates_polynomial_2d():
    """Tensor-product weights integrate x^3 y^2 exactly on [0,2]x[-1,1]: (16/4) * (2/3)."""
    g = _grid((6, 6), (0.0, -1.0), (2.0, 1.0))
    c = g.coordinates("node")
    got = float(jnp.sum(g.measure("node") * c[..., 0] ** 3 * c[..., 1] ** 2))
    assert_roundoff(got - 4.0 * 2.0 / 3.0, scale=8.0, n_ops=49, dtype="float64", label="cc_tensor_poly")


def test_cell_points_are_midpoints():
    """Cell points are midpoints of node intervals and cell volumes are the node differences (section 3.4)."""
    g = _grid((5,), (0.0,), (2.0,))
    x = np.asarray(g.coordinates("node")[:, 0])
    assert_array_roundoff(
        g.coordinates("cell")[:, 0], 0.5 * (x[:-1] + x[1:]), n_ops=2, dtype="float64", label="cheb_midpoints"
    )
    assert_array_roundoff(g.measure("cell"), np.diff(x), n_ops=2, dtype="float64", label="cheb_cell_widths")


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_location_shapes(shape, lower, upper):
    """Point shapes: cell N_d, node N_d + 1, face{d} N_d + 1 along d and N_e elsewhere (section 3 table)."""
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


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"shape": (), "lower": (), "upper": ()}, r"shape=\(\)"),
        ({"shape": (2, 2, 2, 2), "lower": (0.0,) * 4, "upper": (1.0,) * 4}, r"shape=\(2, 2, 2, 2\)"),
        ({"shape": (4, 4), "lower": (0.0,), "upper": (1.0, 1.0)}, r"lower=\(0.0,\)"),
        ({"shape": (4, 4), "lower": (0.0, 0.0), "upper": (1.0,)}, r"upper=\(1.0,\)"),
        ({"shape": (4, 1), "lower": (0.0, 0.0), "upper": (1.0, 1.0)}, r"shape=\(4, 1\)"),
        ({"shape": (4, 0), "lower": (0.0, 0.0), "upper": (1.0, 1.0)}, r"shape=\(4, 0\)"),
        ({"shape": (4,), "lower": (1.0,), "upper": (1.0,)}, r"upper=\(1.0,\)"),
        ({"shape": (4,), "lower": (2.0,), "upper": (1.0,)}, r"lower=\(2.0,\)"),
        ({"shape": (4,), "lower": (0.0,), "upper": (float("inf"),)}, "finite"),
    ],
)
def test_invalid_config_raises(kwargs, match):
    """Each __check_init__ rule (UniformGrid rules plus N_d >= 2) raises ValueError naming the offending value."""
    with pytest.raises(ValueError, match=match):
        ChebyshevGrid(**kwargs)


def test_halo_is_zero_and_nonzero_raises():
    """The halo field is fixed at 0; a corrupted halo is rejected by __check_init__ (halo == 0 rule)."""
    g = _grid((4,), (0.0,), (1.0,))
    assert g.halo == 0
    object.__setattr__(g, "halo", 1)
    with pytest.raises(ValueError, match="halo must be 0, got 1"):
        g.__check_init__()


def test_int_bounds_coerced_to_float_and_isinstance():
    """Integer bounds are stored as floats; the grid implements AbstractGrid."""
    g = _grid((4,), (0,), (2,))
    assert isinstance(g, AbstractGrid)
    assert g.lower == (0.0,)
    assert all(isinstance(x, float) for x in (*g.lower, *g.upper))
    assert g.ndim == 1
    assert g.shape == (4,)


def test_grid_has_no_array_leaves_and_field_has_one():
    """A grid is a leafless pytree, so Field(data, grid) flattens to exactly one leaf (section 3)."""
    g = _grid((3, 4), (0.0, 0.0), (1.0, 1.0))
    assert jax.tree_util.tree_leaves(g) == []
    f = Field(data=jnp.zeros((4, 5, 1)), domain=g, location="node", names=("u",))
    assert len(jax.tree_util.tree_leaves(f)) == 1


def test_coordinates_jit_eager_agree():
    """Jitted and eager evaluation of coordinates and measure agree to round-off (pure function of static config)."""
    g = _grid((6, 5), (0.0, -2.0), (3.0, 1.0))
    for loc in ("cell", "node", "face0", "face1"):
        jit_c = eqx.filter_jit(lambda gg, loc=loc: gg.coordinates(loc))(g)
        jit_m = eqx.filter_jit(lambda gg, loc=loc: gg.measure(loc))(g)
        assert_array_roundoff(jit_c, g.coordinates(loc), n_ops=1, dtype="float64", label=f"cheb_jit_coords_{loc}")
        assert_array_roundoff(jit_m, g.measure(loc), n_ops=1, dtype="float64", label=f"cheb_jit_measure_{loc}")


def test_dtype_follows_default_float():
    """Coordinates and measures use the JAX default float dtype: float64 under x64, float32 without."""
    g = _grid((5, 4), (0.0, 0.0), (1.0, 2.0))
    assert g.coordinates("cell").dtype == jnp.float64
    assert g.measure("node").dtype == jnp.float64
    with jax.enable_x64(False):
        for loc in ("cell", "node", "face1"):
            assert g.coordinates(loc).dtype == jnp.float32
            assert g.measure(loc).dtype == jnp.float32


def test_vmap_over_batch():
    """Vmap of a function that scales grid coordinates by a batch of scalars keeps the (batch, *pts, ndim) shape."""
    g = _grid((6, 5), (0.0, -2.0), (3.0, 1.0))
    out = jax.vmap(lambda s: s * g.coordinates("node"))(jnp.arange(1.0, 4.0))
    assert out.shape == (3, 7, 6, 2)
    assert_array_roundoff(out[1], 2.0 * g.coordinates("node"), n_ops=1, dtype="float64", label="cheb_vmap_coords")


def test_no_retrace():
    """Repeated calls with the same static grid trace once (eqx.debug.assert_max_traces)."""
    g = _grid((6, 5), (0.0, -2.0), (3.0, 1.0))

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(x):
        return x + g.coordinates("node")[..., 0] + g.measure("node")

    jf = jax.jit(f)
    x = jnp.zeros((7, 6))
    jf(x)
    jf(x + 1.0)
    jf(x + 2.0)
