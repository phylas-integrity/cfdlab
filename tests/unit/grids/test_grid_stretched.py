"""cfdlab.grids.stretched: StretchedGrid geometry (criterion P01-C01, stretched-grid part)."""

import dataclasses
import inspect

import equinox as eqx
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from jax.test_util import check_grads
from jaxtyping import TypeCheckError

from cfdlab.core.interfaces import AbstractGrid
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

CONFIGS = [
    pytest.param((7,), (-1.0,), (2.5,), ("tanh",), (1.5,), id="1d"),
    pytest.param((6, 5), (0.0, -2.0), (3.0, 1.0), ("tanh", "sinh"), (2.0, 1.0), id="2d"),
    pytest.param((4, 5, 3), (-1.0, 0.5, 2.0), (1.0, 2.5, 5.0), ("sinh", "uniform", "tanh"), (3.0, 0.0, 0.5), id="3d"),
]


_OK_ARGS = {
    "shape": (4,),
    "lower": (0.0,),
    "upper": (1.0,),
    "maps": ("tanh",),
    "betas": (1.0,),
}


def _grid(shape, lower, upper, maps, betas, halo=2):
    return StretchedGrid(shape=shape, lower=lower, upper=upper, maps=maps, betas=betas, halo=halo)


@pytest.mark.parametrize(("shape", "lower", "upper", "maps", "betas"), CONFIGS)
def test_cell_volumes_sum_to_domain_volume(shape, lower, upper, maps, betas):
    """Cell volumes are node differences, so they telescope to prod(L_d) (exact tiling)."""
    g = _grid(shape, lower, upper, maps, betas)
    v = float(np.prod(np.subtract(upper, lower)))
    assert_roundoff(
        float(jnp.sum(g.measure("cell"))) - v,
        scale=v,
        n_ops=int(np.prod(shape)),
        dtype="float64",
        label=f"stretched_cell_volume_sum_{g.ndim}d",
    )


@pytest.mark.parametrize(("shape", "lower", "upper", "maps", "betas"), CONFIGS)
def test_node_and_face_measures_sum(shape, lower, upper, maps, betas):
    """Dual volumes sum to V; face family d sums to (n_d + 1) V / L_d on wall axes."""
    g = _grid(shape, lower, upper, maps, betas)
    v = float(np.prod(np.subtract(upper, lower)))
    npts = int(np.prod([n + 1 for n in shape]))
    assert_roundoff(
        float(jnp.sum(g.measure("node"))) - v,
        scale=v,
        n_ops=npts,
        dtype="float64",
        label=f"stretched_node_measure_sum_{g.ndim}d",
    )
    for d in range(g.ndim):
        expected = (shape[d] + 1) * v / (upper[d] - lower[d])
        assert_roundoff(
            float(jnp.sum(g.measure(f"face{d}"))) - expected,
            scale=expected,
            n_ops=npts,
            dtype="float64",
            label=f"stretched_face{d}_measure_sum_{g.ndim}d",
        )


@pytest.mark.parametrize(("shape", "lower", "upper", "maps", "betas"), CONFIGS)
def test_face_area_closure_per_cell(shape, lower, upper, maps, betas):
    """Closed surface identity: sum over the faces of a cell of A_f n_f = 0 (Gauss, constant field)."""
    g = _grid(shape, lower, upper, maps, betas)
    worst, amax = 0.0, 0.0
    for d in range(g.ndim):
        a = g.measure(f"face{d}")
        worst = max(worst, float(jnp.max(jnp.abs(jnp.diff(a, axis=d)))))
        amax = max(amax, float(jnp.max(a)))
    assert_roundoff(worst, scale=amax, n_ops=2 * g.ndim, dtype="float64", label=f"stretched_face_closure_{g.ndim}d")


@pytest.mark.parametrize(("shape", "lower", "upper", "maps", "betas"), CONFIGS)
def test_divergence_theorem_linear_field(shape, lower, upper, maps, betas):
    """Discrete divergence theorem for F = x: sum_f A_f n_f . x_f = ndim * V_cell on every cell."""
    g = _grid(shape, lower, upper, maps, betas)
    total = 0.0 * g.measure("cell")
    scale = 0.0
    for d in range(g.ndim):
        flux = g.measure(f"face{d}") * g.coordinates(f"face{d}")[..., d]
        total = total + jnp.diff(flux, axis=d)
        scale = max(scale, float(jnp.max(jnp.abs(flux))))
    assert_roundoff(
        float(jnp.max(jnp.abs(total - g.ndim * g.measure("cell")))),
        scale=scale,
        n_ops=2 * g.ndim,
        dtype="float64",
        label=f"stretched_divergence_theorem_{g.ndim}d",
    )


@pytest.mark.parametrize("kind", ["tanh", "sinh"])
def test_hand_computed_map_values(kind):
    """Map identities: s(0)=0, s(1/2)=1/2, s(1)=1 and odd symmetry s(1 - xi) = 1 - s(xi) (Vinokur 1983)."""
    g = _grid((4,), (-1.0,), (3.0,), (kind,), (2.5,))
    xi = jnp.array([0.0, 0.5, 1.0, 0.2, 0.8])
    x = g.map(xi, 0)
    assert_array_roundoff(x[:3], [-1.0, 1.0, 3.0], n_ops=8, dtype="float64", label=f"hand_map_{kind}")
    assert_roundoff(float(x[3] + x[4]) - 2.0, scale=4.0, n_ops=8, dtype="float64", label=f"map_symmetry_{kind}")


def test_hand_computed_tanh_center():
    """Tanh map on [0, 1], beta = 1, n = 2: center xi = 1/4 maps to (1 + tanh(-1/2)/tanh(1)) / 2 (definition)."""
    g = _grid((2,), (0.0,), (1.0,), ("tanh",), (1.0,), halo=1)
    expected = 0.5 * (1.0 + np.tanh(-0.5) / np.tanh(1.0))
    c = g.coordinates("cell")[:, 0]
    assert_array_roundoff(c, [expected, 1.0 - expected], n_ops=8, dtype="float64", label="hand_tanh_center")
    assert_array_roundoff(
        g.coordinates("node")[:, 0], [0.0, 0.5, 1.0], n_ops=8, dtype="float64", label="hand_tanh_node"
    )
    assert g.computational_spacing == (0.5,)


@pytest.mark.parametrize("kind", ["tanh", "sinh"])
def test_map_valid_outside_unit_interval(kind):
    """The map extends analytically to ghost coordinates xi < 0 and xi > 1 and stays monotone there."""
    g = _grid((8,), (0.0,), (2.0,), (kind,), (1.5,))
    xi = jnp.linspace(-0.25, 1.25, 31)
    x = g.map(xi, 0)
    assert bool(jnp.all(jnp.isfinite(x)))
    assert bool(jnp.all(jnp.diff(x) > 0.0))
    assert float(x[0]) < 0.0
    assert float(x[-1]) > 2.0


@pytest.mark.parametrize("kind", ["uniform", "tanh", "sinh"])
def test_jacobian_matches_autodiff_of_map(kind):
    """Analytic dx/dxi equals jax.grad of the map at cell centers and nodes (chain-rule consistency)."""
    beta = 0.0 if kind == "uniform" else 2.0
    g = _grid((9,), (-1.0,), (2.0,), (kind,), (beta,))
    dmap = jax.vmap(jax.grad(lambda t: g.map(t[None], 0)[0]))
    for loc, node in (("cell", False), ("node", True)):
        ref = dmap(g._xi(0, node))
        assert_array_roundoff(
            g.jacobian(loc)[:, 0], ref, n_ops=8, dtype="float64", label=f"jacobian_autodiff_{kind}_{loc}"
        )


@pytest.mark.parametrize("kind", ["tanh", "sinh"])
def test_map_check_grads(kind):
    """The map is smooth: first and second order forward and reverse derivatives pass check_grads."""
    g = _grid((8,), (0.0,), (2.0,), (kind,), (1.5,))
    check_grads(lambda t: g.map(jnp.asarray(t), 0), (jnp.linspace(-0.1, 1.1, 7),), order=2, modes=("fwd", "rev"))


@given(beta=st.floats(min_value=1e-3, max_value=10.0), kind=st.sampled_from(["tanh", "sinh"]))
def test_jacobian_positive(beta, kind):
    """For 0 < beta <= 10 the Jacobian and the cell volumes are strictly positive (design section 3.2)."""
    g = _grid((16,), (0.0,), (1.0,), (kind,), (beta,), halo=1)
    for loc in ("cell", "node"):
        assert float(jnp.min(g.jacobian(loc))) > 0.0
    assert float(jnp.min(g.measure("cell"))) > 0.0


@pytest.mark.parametrize("kind", ["tanh", "sinh"])
def test_jacobian_matches_node_differences(kind):
    """Node differences over 1/n approximate J at centers with observed order 2 (central difference, n = 16..256)."""
    ns = [16, 32, 64, 128, 256]
    errs = []
    for n in ns:
        g = _grid((n,), (0.0,), (1.0,), (kind,), (1.5,), halo=1)
        fd = jnp.diff(g.coordinates("node")[:, 0]) * n
        errs.append(float(jnp.max(jnp.abs(fd - g.jacobian("cell")[:, 0]))))
    j_max = float(jnp.max(g.jacobian("cell")))
    assert_convergence_order(
        [1.0 / n for n in ns], errs, expected=2.0, reference_abs=j_max, label=f"jacobian_node_diff_{kind}", n_ops_hint=2
    )


@pytest.mark.parametrize(("shape", "lower", "upper"), [((7,), (-1.0,), (2.5,)), ((6, 5), (0.0, -2.0), (3.0, 1.0))])
def test_uniform_map_equals_uniform_grid(shape, lower, upper):
    """The 'uniform' map reproduces UniformGrid coordinates, measures and Jacobian L_d to round-off."""
    nd = len(shape)
    s = _grid(shape, lower, upper, ("uniform",) * nd, (0.0,) * nd)
    u = UniformGrid(shape=shape, lower=lower, upper=upper, halo=2)
    for loc in ["cell", "node", *(f"face{d}" for d in range(nd))]:
        assert_array_roundoff(
            s.coordinates(loc), u.coordinates(loc), n_ops=4, dtype="float64", label=f"uniform_equiv_coords_{loc}"
        )
        assert_array_roundoff(
            s.measure(loc), u.measure(loc), n_ops=4, dtype="float64", label=f"uniform_equiv_measure_{loc}"
        )
    expected_j = jnp.asarray([b - a for a, b in zip(lower, upper, strict=True)])
    assert_array_roundoff(
        s.jacobian("cell")[(0,) * nd], expected_j, n_ops=1, dtype="float64", label="uniform_equiv_jacobian"
    )


@pytest.mark.parametrize(("shape", "lower", "upper", "maps", "betas"), CONFIGS)
def test_location_shapes(shape, lower, upper, maps, betas):
    """Point shapes: cell n_d, node n_d + 1, face{d} n_d + 1 along d and n_e elsewhere (section 3 table)."""
    g = _grid(shape, lower, upper, maps, betas)
    nd = g.ndim
    expected = {"cell": shape, "node": tuple(n + 1 for n in shape)}
    for d in range(nd):
        expected[f"face{d}"] = tuple(n + 1 if e == d else n for e, n in enumerate(shape))
    for loc, pts in expected.items():
        assert g.coordinates(loc).shape == (*pts, nd)
        assert g.measure(loc).shape == pts
        assert g.jacobian(loc).shape == (*pts, nd)


@pytest.mark.parametrize("location", ["particle", "dof", "face1", "face2"])
def test_invalid_location_raises(location):
    """Locations that a 1D grid cannot hold raise ValueError naming the location."""
    g = _grid((5,), (0.0,), (1.0,), ("tanh",), (1.0,))
    for call in (g.coordinates, g.measure, g.jacobian):
        with pytest.raises(ValueError, match=location):
            call(location)


def test_invalid_axis_raises():
    """Map rejects an axis outside 0..ndim-1 with ValueError naming the axis."""
    g = _grid((5,), (0.0,), (1.0,), ("tanh",), (1.0,))
    with pytest.raises(ValueError, match="axis must satisfy 0 <= axis < 1, got 1"):
        g.map(jnp.zeros(3), 1)


_OK = {"shape": (4,), "lower": (0.0,), "upper": (1.0,), "maps": ("tanh",), "betas": (1.0,), "halo": 1}


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"shape": (), "lower": (), "upper": (), "maps": (), "betas": ()}, r"shape=\(\)"),
        (
            {"shape": (2,) * 4, "lower": (0.0,) * 4, "upper": (1.0,) * 4, "maps": ("tanh",) * 4, "betas": (1.0,) * 4},
            r"shape=\(2, 2, 2, 2\)",
        ),
        ({"lower": (0.0, 0.0)}, r"lower=\(0.0, 0.0\)"),
        ({"upper": (1.0, 1.0)}, r"upper=\(1.0, 1.0\)"),
        ({"maps": ("tanh", "tanh")}, r"maps=\('tanh', 'tanh'\)"),
        ({"betas": (1.0, 1.0)}, r"betas=\(1.0, 1.0\)"),
        ({"shape": (0,)}, r"shape=\(0,\)"),
        ({"upper": (float("inf"),)}, "finite"),
        ({"lower": (1.0,)}, r"lower=\(1.0,\)"),
        ({"halo": -1}, "halo must be >= 0, got -1"),
        ({"betas": (0.0,)}, r"0 < beta <= 10.0 for the 'tanh' map, got 0.0"),
        ({"betas": (10.5,)}, r"got 10.5"),
        ({"betas": (-1.0,)}, r"got -1.0"),
        ({"betas": (float("nan"),)}, r"got nan"),
        ({"maps": ("sinh",), "betas": (11.0,)}, r"'sinh' map, got 11.0"),
        ({"maps": ("uniform",), "betas": (1.0,)}, r"'uniform' map, got 1.0"),
    ],
)
def test_invalid_config_raises(override, match):
    """Each __check_init__ rule raises ValueError whose message names the offending value."""
    with pytest.raises(ValueError, match=match):
        StretchedGrid(**{**_OK, **override})


def test_unknown_map_rejected():
    """An unknown map name is rejected (ValueError from __check_init__, or the typing hook's Literal check first)."""
    with pytest.raises((ValueError, TypeCheckError), match="cosh"):
        StretchedGrid(**{**_OK, "maps": ("cosh",)})


def test_unknown_map_check_init_raises_value_error():
    """__check_init__ itself raises ValueError for an unknown map (instance built bypassing validation and the hook)."""
    bad = object.__new__(StretchedGrid)
    for f in dataclasses.fields(StretchedGrid):
        object.__setattr__(bad, f.name, getattr(_grid(**_OK_ARGS), f.name))
    object.__setattr__(bad, "maps", ("cosh",))
    with pytest.raises(ValueError, match=r"map must be one of .*'cosh'"):
        inspect.unwrap(StretchedGrid.__check_init__)(bad)


def test_int_inputs_coerced_and_beta_bound_accepted():
    """Integer bounds and betas are coerced to float; beta = 10 is accepted (positivity limit)."""
    g = _grid((4,), (0,), (2,), ("tanh",), (10,))
    assert isinstance(g, AbstractGrid)
    assert g.lower == (0.0,)
    assert all(isinstance(x, float) for x in (*g.lower, *g.upper, *g.betas, *g.computational_spacing))
    assert float(jnp.min(g.measure("cell"))) > 0.0


def test_grid_has_no_array_leaves():
    """A grid is a leafless pytree, so Field(data, grid) flattens to exactly one leaf (section 3)."""
    g = _grid((3, 4), (0.0, 0.0), (1.0, 1.0), ("tanh", "sinh"), (1.0, 1.0))
    assert jax.tree_util.tree_leaves(g) == []


def test_coordinates_jit_eager_agree():
    """Jitted and eager coordinates, measure and jacobian agree (pure function of static config)."""
    g = _grid((6, 5), (0.0, -2.0), (3.0, 1.0), ("tanh", "sinh"), (2.0, 1.0))
    for loc in ("cell", "node", "face0", "face1"):
        for name in ("coordinates", "measure", "jacobian"):
            eager = getattr(g, name)(loc)
            jitted = eqx.filter_jit(lambda gg, loc=loc, name=name: getattr(gg, name)(loc))(g)
            assert_array_roundoff(jitted, eager, n_ops=8, dtype="float64", label=f"jit_{name}_{loc}")


def test_dtype_follows_default_float_and_float32_map():
    """Outputs use the JAX default float; the map keeps float32 inputs float32 (dtype-generic)."""
    g = _grid((5, 4), (0.0, 0.0), (1.0, 2.0), ("tanh", "sinh"), (1.0, 2.0))
    assert g.coordinates("cell").dtype == jnp.float64
    assert g.jacobian("node").dtype == jnp.float64
    assert g.map(jnp.zeros(3, dtype=jnp.float32), 0).dtype == jnp.float32
    with jax.enable_x64(False):
        for loc in ("cell", "node", "face0"):
            assert g.coordinates(loc).dtype == jnp.float32
            assert g.measure(loc).dtype == jnp.float32
            assert g.jacobian(loc).dtype == jnp.float32


def test_vmap_over_batch():
    """Vmap of map over a batch of xi vectors keeps the (batch, n) shape and matches the unbatched map."""
    g = _grid((6,), (0.0,), (3.0,), ("sinh",), (1.5,))
    xi = jnp.linspace(0.0, 1.0, 12).reshape(3, 4)
    out = jax.vmap(lambda t: g.map(t, 0))(xi)
    assert out.shape == (3, 4)
    assert_array_roundoff(out[1], g.map(xi[1], 0), n_ops=8, dtype="float64", label="vmap_map")


def test_no_retrace():
    """Repeated calls with the same static grid trace once (eqx.debug.assert_max_traces)."""
    g = _grid((6, 5), (0.0, -2.0), (3.0, 1.0), ("tanh", "sinh"), (2.0, 1.0))

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(x):
        return x + g.coordinates("cell")[..., 0] + g.measure("cell") + g.jacobian("cell")[..., 1]

    jf = jax.jit(f)
    x = jnp.zeros((6, 5))
    jf(x)
    jf(x + 1.0)
    jf(x + 2.0)
