"""cfdlab.meshes.quad: QuadMesh geometry, connectivity and mesh-Field transforms (step 19b)."""

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads
from jaxtyping import TypeCheckError

from cfdlab.core import field as F
from cfdlab.core.interfaces import AbstractMesh, Field
from cfdlab.meshes.quad import QuadMesh, _validate, check_quad_mesh, structured_quad_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

UNIT_QUAD = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
UNIT_HEX = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float
)

STRUCTURED = [
    pytest.param((3, 2), (0.0, -1.0), (3.0, 1.0), id="2d"),
    pytest.param((2, 3, 2), (-1.0, 0.0, 2.0), (1.0, 3.0, 4.0), id="3d"),
]


def _single(ndim, dtype=jnp.float64):
    pts = UNIT_QUAD if ndim == 2 else UNIT_HEX
    return QuadMesh(jnp.asarray(pts, dtype=dtype), jnp.arange(2**ndim, dtype=jnp.int32)[None, :])


def _perturbed(shape, lower, upper, seed, amp=0.2):
    """Structured mesh whose interior nodes are moved by at most amp * h (boundary nodes fixed)."""
    m = structured_quad_mesh(shape, lower, upper)
    h = (np.asarray(upper) - np.asarray(lower)) / np.asarray(shape)
    x = np.array(m.nodes)
    rng = np.random.default_rng(seed)
    interior = np.all((np.abs(x - np.asarray(lower)) > 1e-12) & (np.abs(x - np.asarray(upper)) > 1e-12), axis=1)
    x[interior] += amp * h * rng.uniform(-1.0, 1.0, size=(int(interior.sum()), len(shape)))
    return eqx.tree_at(lambda mm: mm.nodes, m, jnp.asarray(x))


# ---------- hand values -------------------------------------------------------------------------


def test_unit_cell_hand_values():
    """Unit square and unit cube: volume 1, centroid 1/2, node weights V / 2^d (exact Gauss quadrature of det J)."""
    for ndim in (2, 3):
        m = _single(ndim)
        assert isinstance(m, AbstractMesh)
        assert m.ndim == ndim
        assert_array_roundoff(m.measure("cell"), [1.0], n_ops=8, dtype="float64", label=f"unit_volume_{ndim}d")
        assert_array_roundoff(
            m.coordinates("cell"), np.full((1, ndim), 0.5), n_ops=8, dtype="float64", label=f"unit_centroid_{ndim}d"
        )
        assert_array_roundoff(
            m.measure("node"), np.full(2**ndim, 0.5**ndim), n_ops=8, dtype="float64", label=f"unit_nodew_{ndim}d"
        )
        assert_array_roundoff(m.coordinates("node"), m.nodes, n_ops=1, dtype="float64", label=f"nodes_{ndim}d")


def test_trapezoid_area_hand_value():
    """Trapezoid (0,0),(2,0),(1,1),(0,1): area (2 + 1) / 2 * 1 = 3/2 (shoelace formula)."""
    pts = jnp.asarray([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    m = QuadMesh(pts, jnp.arange(4)[None, :])
    assert_array_roundoff(m.measure("cell"), [1.5], n_ops=8, dtype="float64", label="trapezoid_area")


def test_frustum_volume_hand_value():
    """Hex with unit bottom and 2 x 2 top at z = 1 is a frustum: V = h/3 (A1 + A2 + sqrt(A1 A2)) = 7/3."""
    pts = UNIT_HEX.copy()
    pts[4:, :2] *= 2.0
    m = QuadMesh(jnp.asarray(pts), jnp.arange(8)[None, :])
    assert_array_roundoff(m.measure("cell"), [7.0 / 3.0], n_ops=30, dtype="float64", label="frustum_volume")


def test_box_cell_facet_normals_hand_values():
    """Axis-aligned cell with sides (a, b[, c]): outward area-weighted normals are +-area e_d (local facet table)."""
    pts2 = UNIT_QUAD * np.array([2.0, 3.0])
    n2 = QuadMesh(jnp.asarray(pts2), jnp.arange(4)[None, :]).facet_normals()
    want2 = np.array([[[0.0, -2.0], [3.0, 0.0], [0.0, 2.0], [-3.0, 0.0]]])
    assert n2.shape == (1, 4, 2)
    assert_array_roundoff(n2, want2, n_ops=8, dtype="float64", label="normals_rect")
    pts3 = UNIT_HEX * np.array([2.0, 3.0, 5.0])
    n3 = QuadMesh(jnp.asarray(pts3), jnp.arange(8)[None, :]).facet_normals()
    # x faces 3 * 5, y faces 2 * 5, z faces 2 * 3
    want3 = np.array([[[-15.0, 0, 0], [15.0, 0, 0], [0, -10.0, 0], [0, 10.0, 0], [0, 0, -6.0], [0, 0, 6.0]]])
    assert n3.shape == (1, 6, 3)
    assert_array_roundoff(n3, want3, n_ops=16, dtype="float64", label="normals_box")


def test_structured_vtk_ordering_hand_values():
    """First cell of a 2-cell strip lists nodes in counterclockwise (2D) and VTK hexahedron (3D) order."""
    m2 = structured_quad_mesh((2, 1), (0.0, 0.0), (2.0, 1.0))
    x2 = np.asarray(m2.nodes)[np.asarray(m2.cells)[0]]
    assert_array_roundoff(x2, UNIT_QUAD, n_ops=2, dtype="float64", label="ccw_cell0")
    m3 = structured_quad_mesh((1, 1, 2), (0.0, 0.0, 0.0), (1.0, 1.0, 2.0))
    x3 = np.asarray(m3.nodes)[np.asarray(m3.cells)[1]] - np.array([0.0, 0.0, 1.0])
    assert_array_roundoff(x3, UNIT_HEX, n_ops=2, dtype="float64", label="vtk_hex_cell1")


@pytest.mark.parametrize(
    ("shape", "expected"),
    [((3, 2), (4 * 2 + 3 * 3, 10)), ((2, 2, 2), (3 * 3 * 2 * 2, 24))],
)
def test_facet_counts(shape, expected):
    """Facet counts of a structured box: sum_d (n_d + 1) prod_{e != d} n_e; boundary facets = surface cells."""
    m = structured_quad_mesh(shape, (0.0,) * len(shape), (1.0,) * len(shape))
    n_facets, n_bnd = expected
    assert m.facets.shape == (n_facets, 2 ** (len(shape) - 1))
    assert m.cell_facets.shape == (int(np.prod(shape)), 2 * len(shape))
    assert m.facet_cells.shape == (n_facets, 2)
    assert int(jnp.sum(m.facet_cells[:, 1] < 0)) == n_bnd
    assert int(jnp.sum(m.facet_cells[:, 0] < 0)) == 0


# ---------- laws and invariants ---------------------------------------------------------------------


@pytest.mark.parametrize(("shape", "lower", "upper"), STRUCTURED)
def test_volumes_sum_to_box_volume(shape, lower, upper):
    """Tiling: cell volumes and lumped node weights each sum to prod(upper - lower) on a structured mesh."""
    m = structured_quad_mesh(shape, lower, upper)
    v = float(np.prod(np.asarray(upper) - np.asarray(lower)))
    n = int(np.prod(shape))
    assert_roundoff(
        float(jnp.sum(m.measure("cell"))) - v, scale=v, n_ops=8 * n, dtype="float64", label=f"vol_sum_{m.ndim}d"
    )
    assert_roundoff(
        float(jnp.sum(m.measure("node"))) - v, scale=v, n_ops=16 * n, dtype="float64", label=f"nodew_sum_{m.ndim}d"
    )
    assert float(jnp.min(m.measure("cell"))) > 0.0


@pytest.mark.parametrize(("shape", "lower", "upper"), STRUCTURED)
def test_facet_normals_close_each_cell(shape, lower, upper):
    """Closed-surface identity: sum_f n_f = 0 on every cell, also for distorted (non-affine) cells."""
    m = _perturbed(shape, lower, upper, seed=3)
    nf = m.facet_normals()
    amax = float(jnp.max(jnp.abs(nf)))
    assert_roundoff(
        float(jnp.max(jnp.abs(jnp.sum(nf, axis=1)))), scale=amax, n_ops=32, dtype="float64", label=f"closure_{m.ndim}d"
    )


@pytest.mark.parametrize(("shape", "lower", "upper"), STRUCTURED)
def test_shared_facets_have_opposite_normals(shape, lower, upper):
    """Conservation: the two cells sharing an interior facet see equal and opposite area-weighted normals."""
    m = _perturbed(shape, lower, upper, seed=5)
    nf = np.asarray(m.facet_normals())
    cf, fc = np.asarray(m.cell_facets), np.asarray(m.facet_cells)
    interior = np.nonzero(fc[:, 1] >= 0)[0]
    assert interior.size > 0
    worst = 0.0
    for f in interior:
        c0, c1 = fc[f]
        n0 = nf[c0, int(np.nonzero(cf[c0] == f)[0][0])]
        n1 = nf[c1, int(np.nonzero(cf[c1] == f)[0][0])]
        worst = max(worst, float(np.max(np.abs(n0 + n1))))
    assert_roundoff(
        worst, scale=float(np.max(np.abs(nf))), n_ops=16, dtype="float64", label=f"shared_normals_{m.ndim}d"
    )


@pytest.mark.parametrize(("shape", "lower", "upper"), STRUCTURED)
def test_cell_facets_and_facet_cells_are_consistent(shape, lower, upper):
    """Connectivity: facet f lists cell c iff cell_facets[c] contains f; boundary_nodes lie on the box surface."""
    m = structured_quad_mesh(shape, lower, upper)
    cf, fc = np.asarray(m.cell_facets), np.asarray(m.facet_cells)
    for f in range(fc.shape[0]):
        owners = sorted(c for c in range(cf.shape[0]) if f in cf[c])
        assert owners == sorted(int(c) for c in fc[f] if c >= 0)
    bnd = np.asarray(m.boundary_nodes())
    x = np.asarray(m.nodes)
    on_box = np.any((np.abs(x - np.asarray(lower)) < 1e-12) | (np.abs(x - np.asarray(upper)) < 1e-12), axis=1)
    assert sorted(bnd.tolist()) == np.nonzero(on_box)[0].tolist()


@given(st.integers(1, 4), st.integers(1, 4), st.integers(0, 10_000))
def test_perturbed_2d_mesh_still_tiles_the_box(nx, ny, seed):
    """Property: moving interior nodes changes cell areas but not their sum (Gauss quadrature is exact)."""
    m = _perturbed((nx, ny), (0.0, 0.0), (2.0, 3.0), seed)
    assert_roundoff(
        float(jnp.sum(m.measure("cell"))) - 6.0, scale=6.0, n_ops=8 * nx * ny, dtype="float64", label="perturbed_area"
    )
    assert float(jnp.min(m.measure("cell"))) > 0.0


@given(st.integers(1, 3), st.integers(1, 3), st.integers(1, 3), st.integers(0, 10_000))
def test_perturbed_3d_mesh_still_tiles_the_box(nx, ny, nz, seed):
    """Property: interior-node perturbation of a hex mesh preserves the total volume (trilinear Jacobian exact)."""
    m = _perturbed((nx, ny, nz), (0.0, 0.0, 0.0), (1.0, 2.0, 3.0), seed)
    assert_roundoff(
        float(jnp.sum(m.measure("cell"))) - 6.0,
        scale=6.0,
        n_ops=16 * nx * ny * nz,
        dtype="float64",
        label="perturbed_volume",
    )


# ---------- shape, dtype, transforms --------------------------------------------------------------------


@pytest.mark.parametrize("ndim", [2, 3])
def test_shapes_and_dtypes_float32_preserved(ndim):
    """Shape contract and dtype propagation: float32 nodes give float32 coordinates, measures and normals."""
    m = _single(ndim, jnp.float32)
    nv = 2**ndim
    assert m.coordinates("node").shape == (nv, ndim)
    assert m.coordinates("cell").shape == (1, ndim)
    assert m.measure("cell").shape == (1,)
    assert m.measure("node").shape == (nv,)
    assert m.facet_normals().shape == (1, 2 * ndim, ndim)
    for out in (m.coordinates("cell"), m.measure("cell"), m.measure("node"), m.facet_normals()):
        assert out.dtype == jnp.float32
    assert _single(ndim).measure("cell").dtype == jnp.float64


def test_jit_eager_agree_and_vmap_over_nodes():
    """Jit equals eager; vmap over a batch of node arrays (volume scales as s^d for nodes scaled by s)."""
    m = _perturbed((3, 2, 2), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), seed=1)
    eager = m.measure("cell")
    jitted = eqx.filter_jit(lambda mm: mm.measure("cell"))(m)
    assert_array_roundoff(jitted, eager, n_ops=24, dtype="float64", label="jit_vs_eager_measure")
    scales = jnp.asarray([1.0, 2.0, 3.0])
    mb = eqx.tree_at(lambda mm: mm.nodes, m, scales[:, None, None] * m.nodes[None])
    axes = eqx.tree_at(lambda mm: mm.nodes, jax.tree_util.tree_map(lambda _: None, m), 0, is_leaf=lambda x: x is None)
    got = eqx.filter_vmap(lambda mm: mm.measure("cell"), in_axes=(axes,))(mb)
    assert got.shape == (3, m.cells.shape[0])
    assert_array_roundoff(got, scales[:, None] ** 3 * eager[None], n_ops=40, dtype="float64", label="vmap_measure")


@pytest.mark.parametrize("ndim", [2, 3])
def test_volume_gradient_wrt_nodes(ndim):
    """d(volume)/d(nodes) by AD: shoelace gradient (2D); check_grads order 2 (fwd and rev) in 2D and 3D."""
    m = _single(ndim)

    def total(x):
        return jnp.sum(eqx.tree_at(lambda mm: mm.nodes, m, jnp.asarray(x)).measure("cell") ** 2)

    check_grads(total, (m.nodes,), order=2, modes=["fwd", "rev"])
    if ndim == 2:
        x = np.asarray(m.nodes)
        want = np.stack([np.roll(x[:, 1], -1) - np.roll(x[:, 1], 1), np.roll(x[:, 0], 1) - np.roll(x[:, 0], -1)], 1) / 2
        got = jax.grad(lambda y: eqx.tree_at(lambda mm: mm.nodes, m, y).measure("cell").sum())(m.nodes)
        assert_array_roundoff(got, want, n_ops=8, dtype="float64", label="shoelace_gradient")


def test_no_retracing_and_no_tracer_leaks():
    """Repeated jitted calls on meshes with equal structure trace once; jax.checking_leaks finds no leak."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def volume(mm):
        return mm.measure("cell")

    fn = eqx.filter_jit(volume)
    a = structured_quad_mesh((2, 2), (0.0, 0.0), (1.0, 1.0))
    b = structured_quad_mesh((2, 2), (0.0, 0.0), (2.0, 2.0))
    fn(a)
    fn(b)
    with jax.checking_leaks():
        eqx.filter_jit(lambda mm: mm.facet_normals())(a)


def test_mesh_field_transforms():
    """Real QuadMesh fields round-trip through flatten, jit, vmap, grad and core.field operations (P01-C02)."""
    m = structured_quad_mesh((3, 2), (0.0, 0.0), (3.0, 2.0))
    fc = F.from_function(m, "cell", lambda x: x[..., :1] ** 2 + x[..., 1:], ("q",))
    fn = F.make_field(jnp.arange(12.0).reshape(12, 1), m, "node", ("q",))
    assert fc.data.shape == (6, 1)
    assert fn.data.shape == (12, 1)
    leaves, treedef = jax.tree_util.tree_flatten(fc)
    assert len(leaves) == 6  # data, nodes, cells, facets, cell_facets, facet_cells
    back = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(back, Field)
    assert back.names == ("q",)
    assert back.location == "cell"
    assert_array_roundoff(back.data, fc.data, n_ops=1, dtype="float64", label="roundtrip_data")
    assert bool(jnp.all(back.domain.cells == m.cells))
    ident = eqx.filter_jit(lambda f: f)(fc)
    assert_array_roundoff(ident.data, fc.data, n_ops=1, dtype="float64", label="jit_identity")
    one = F.with_data(fc, jnp.ones_like(fc.data))
    assert_roundoff(float(F.inner(one, one)) - 6.0, scale=6.0, n_ops=48, dtype="float64", label="inner_area")
    assert_roundoff(float(F.norm(one, "l2")) - np.sqrt(6.0), scale=3.0, n_ops=48, dtype="float64", label="l2_area")
    batch = eqx.tree_at(lambda f: f.data, fc, jnp.stack([fc.data, 2.0 * fc.data]))
    axes = eqx.tree_at(lambda f: f.data, jax.tree_util.tree_map(lambda _: None, fc), 0, is_leaf=lambda x: x is None)
    got = eqx.filter_vmap(lambda f: F.inner(f, one), in_axes=(axes,))(batch)
    base = float(F.inner(fc, one))
    assert_array_roundoff(got, np.array([base, 2.0 * base]), n_ops=48, dtype="float64", label="vmap_inner")
    g = eqx.filter_grad(lambda f: jnp.sum(f.data**2))(fc)
    assert_array_roundoff(g.data, 2.0 * fc.data, n_ops=1, dtype="float64", label="grad_mesh_field")
    assert g.domain.cells is None
    other = structured_quad_mesh((2, 2), (0.0, 0.0), (1.0, 1.0))
    with pytest.raises(ValueError, match="domain mismatch"):
        F.check_compatible(fc, F.from_function(other, "cell", lambda x: x[..., :1], ("q",)))
    F.check_compatible(fc, F.add(fc, fc))
    with pytest.raises(ValueError, match="location"):
        F.add(fc, F.from_function(m, "node", lambda x: x[..., :1], ("q",)))
    with pytest.raises(ValueError, match="point shape"):
        F.make_field(jnp.zeros((5, 1)), m, "cell", ("q",))
    with pytest.raises(ValueError, match="face0"):
        F.point_shape(m, "face0")


# ---------- validation ------------------------------------------------------------------------------------


@pytest.mark.parametrize("location", ["face0", "face1", "particle", "dof"])
def test_unsupported_location_raises(location):
    """Only node and cell locations exist on a mesh; others raise ValueError naming the location."""
    m = _single(2)
    with pytest.raises(ValueError, match=location):
        m.coordinates(location)
    with pytest.raises(ValueError, match=location):
        m.measure(location)


def test_invalid_construction_raises():
    """Static configuration rules: ndim in (2, 3), n_vert = 2^ndim, integer cells, float nodes, node index range."""
    x2, c4 = jnp.asarray(UNIT_QUAD), jnp.arange(4)[None, :]
    with pytest.raises(ValueError, match="ndim"):
        QuadMesh(jnp.zeros((4, 1)), c4)
    with pytest.raises(ValueError, match="ndim"):
        QuadMesh(jnp.zeros((16, 4)), jnp.arange(16)[None, :])
    with pytest.raises(ValueError, match="n_vert"):
        QuadMesh(x2, jnp.arange(3)[None, :])
    with pytest.raises(ValueError, match="n_vert"):
        QuadMesh(jnp.asarray(UNIT_HEX), jnp.arange(6)[None, :])
    # dtype violations: under pytest the jaxtyping hook fires first (the ValueError branches are
    # covered by test_validate_branches_without_type_hook)
    with pytest.raises(TypeCheckError):
        QuadMesh(x2, c4.astype(jnp.float64))
    with pytest.raises(TypeCheckError):
        QuadMesh(jnp.arange(8).reshape(4, 2), c4)
    with pytest.raises(ValueError, match="node index"):
        QuadMesh(x2, jnp.asarray([[0, 1, 2, 4]]))
    with pytest.raises(ValueError, match="node index"):
        QuadMesh(x2, jnp.asarray([[0, 1, 2, -1]]))


def test_validate_branches_without_type_hook():
    """Static rules (rank, integer cells, float nodes, ndim consistency) raise ValueError without the type hook."""
    validate = inspect.unwrap(_validate)
    x2, c4 = jnp.asarray(UNIT_QUAD), jnp.arange(4)[None, :]
    with pytest.raises(ValueError, match="2D arrays"):
        validate(x2[None], c4)
    with pytest.raises(ValueError, match="2D arrays"):
        validate(x2, c4[0])
    with pytest.raises(ValueError, match="integer dtype"):
        validate(x2, c4.astype(jnp.float64))
    with pytest.raises(ValueError, match="floating dtype"):
        validate(jnp.arange(8).reshape(4, 2), c4)
    validate(x2, c4)  # a valid pair passes
    mesh = structured_quad_mesh((2, 2), (0.0, 0.0), (1.0, 1.0))
    bad = object.__new__(QuadMesh)
    for name in ("nodes", "cells", "facets", "cell_facets", "facet_cells"):
        object.__setattr__(bad, name, getattr(mesh, name))
    object.__setattr__(bad, "ndim", 3)
    with pytest.raises(ValueError, match="does not match"):
        inspect.unwrap(QuadMesh.__check_init__)(bad)


def test_construction_inside_jit_raises():
    """Connectivity is static: building a QuadMesh from traced cells raises ValueError (contract section 4.1)."""
    x = jnp.asarray(UNIT_QUAD)

    @jax.jit
    def build(cells):
        return QuadMesh(x, cells).measure("cell")

    with pytest.raises(ValueError, match="static"):
        build(jnp.arange(4)[None, :])


def test_non_manifold_facet_raises():
    """A facet shared by three cells is not a conforming mesh and raises ValueError."""
    x = jnp.asarray([[0.0, 0], [1, 0], [1, 1], [0, 1], [1, 2], [0, 2], [1, -1], [0, -1]])
    cells = jnp.asarray([[0, 1, 2, 3], [0, 1, 4, 5], [1, 0, 7, 6]])
    with pytest.raises(ValueError, match="more than two cells"):
        QuadMesh(x, cells)


def test_check_quad_mesh_accepts_and_rejects():
    """check_quad_mesh passes valid meshes and raises ValueError for an inverted cell or a bad index."""
    for ndim in (2, 3):
        check_quad_mesh(_single(ndim))
    check_quad_mesh(structured_quad_mesh((2, 2), (0.0, 0.0), (1.0, 1.0)))
    flipped = QuadMesh(jnp.asarray(UNIT_QUAD), jnp.asarray([[0, 3, 2, 1]]))
    with pytest.raises(ValueError, match="non-positive volume"):
        check_quad_mesh(flipped)
    hexflip = QuadMesh(jnp.asarray(UNIT_HEX), jnp.asarray([[4, 5, 6, 7, 0, 1, 2, 3]]))
    with pytest.raises(ValueError, match="non-positive volume"):
        check_quad_mesh(hexflip)
    bad = eqx.tree_at(lambda mm: mm.cells, _single(2), jnp.asarray([[0, 1, 2, 9]]))
    with pytest.raises(ValueError, match="node index"):
        check_quad_mesh(bad)


@pytest.mark.parametrize(
    ("shape", "lower", "upper", "match"),
    [
        ((3,), (0.0,), (1.0,), "ndim"),
        ((2, 2, 2, 2), (0.0,) * 4, (1.0,) * 4, "ndim"),
        ((2, 2), (0.0,), (1.0, 1.0), "length"),
        ((2, 0), (0.0, 0.0), (1.0, 1.0), "shape"),
        ((2, 2), (0.0, 0.0), (1.0, 0.0), "upper"),
        ((2, 2), (0.0, 0.0), (1.0, float("inf")), "finite"),
    ],
)
def test_structured_quad_mesh_invalid_raises(shape, lower, upper, match):
    """structured_quad_mesh rejects bad ndim, mismatched lengths, empty axes and degenerate or infinite bounds."""
    with pytest.raises(ValueError, match=match):
        structured_quad_mesh(shape, lower, upper)


def test_structured_int_bounds_and_dtype():
    """Integer bounds are accepted; nodes use the JAX default float dtype and cells an integer dtype."""
    m = structured_quad_mesh((2, 2), (0, 0), (2, 2))
    assert m.nodes.dtype == jnp.float64
    assert jnp.issubdtype(m.cells.dtype, jnp.integer)
    assert_roundoff(float(jnp.sum(m.measure("cell"))) - 4.0, scale=4.0, n_ops=32, dtype="float64", label="int_bounds")
