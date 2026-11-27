"""cfdlab.meshes.simplex: SimplexMesh geometry, connectivity, checks and Field transforms."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import TypeCheckError

from cfdlab.core import field as F
from cfdlab.core.interfaces import AbstractMesh, Field
from cfdlab.meshes.simplex import SimplexMesh, check_simplex_mesh, structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

CONFIGS = [
    pytest.param((3, 2), (0.0, -1.0), (1.5, 1.0), id="2d"),
    pytest.param((2, 3, 2), (-1.0, 0.0, 0.5), (1.0, 2.0, 2.5), id="3d"),
]


def _tri(dtype=jnp.float64):
    nodes = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=dtype)
    return SimplexMesh(nodes, jnp.asarray([[0, 1, 2]], dtype=jnp.int32))


def _tet(dtype=jnp.float64):
    nodes = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype)
    return SimplexMesh(nodes, jnp.asarray([[0, 1, 2, 3]], dtype=jnp.int32))


def _square(dtype=jnp.float64):
    nodes = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=dtype)
    return SimplexMesh(nodes, jnp.asarray([[0, 1, 2], [0, 2, 3]], dtype=jnp.int32))


def _volume(lower, upper):
    return math.prod(u - lo for lo, u in zip(lower, upper, strict=True))


def test_is_abstract_mesh():
    """SimplexMesh implements the AbstractMesh interface (interfaces.py hierarchy law)."""
    m = _tri()
    assert isinstance(m, AbstractMesh)
    assert m.ndim == 2
    assert m.cells.shape == (1, 3)


def test_hand_values_triangle():
    """Unit right triangle: centroid (1/3, 1/3), area 1/2, outward area-weighted normals (1,1), (-1,0), (0,-1)."""
    m = _tri()
    assert_array_roundoff(m.coordinates("node"), m.nodes, n_ops=1, dtype="float64", label="tri_nodes")
    assert_array_roundoff(m.coordinates("cell"), [[1 / 3, 1 / 3]], n_ops=3, dtype="float64", label="tri_centroid")
    assert_roundoff(float(m.measure("cell")[0]) - 0.5, scale=0.5, n_ops=3, dtype="float64", label="tri_area")
    assert_array_roundoff(m.measure("node"), [1 / 6] * 3, n_ops=3, dtype="float64", label="tri_lumped")
    want = np.array([[[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]])
    assert_array_roundoff(m.facet_normals(), want, n_ops=4, dtype="float64", label="tri_normals")
    assert m.facets.shape == (3, 2)
    assert m.facet_cells.shape == (3, 2)
    assert bool(jnp.all(m.facet_cells[:, 0] == 0))
    assert bool(jnp.all(m.facet_cells[:, 1] == -1))
    assert jnp.array_equal(m.boundary_nodes(), jnp.arange(3))


def test_hand_values_tetrahedron():
    """Unit corner tetrahedron: volume 1/6, face areas (1/2, 1/2, 1/2, sqrt(3)/2) with outward normals."""
    m = _tet()
    assert_roundoff(float(m.measure("cell")[0]) - 1 / 6, scale=1 / 6, n_ops=6, dtype="float64", label="tet_volume")
    assert_array_roundoff(m.measure("node"), [1 / 24] * 4, n_ops=6, dtype="float64", label="tet_lumped")
    want = np.array([[[1, 1, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]]) / 2.0
    assert_array_roundoff(m.facet_normals(), want, n_ops=8, dtype="float64", label="tet_normals")
    assert_array_roundoff(m.coordinates("cell"), [[0.25] * 3], n_ops=4, dtype="float64", label="tet_centroid")
    assert m.facets.shape == (4, 3)


def test_two_triangle_connectivity():
    """Square split on the diagonal 0-2: facet-cell table has exactly one interior facet shared by both cells."""
    m = _square()
    assert m.facets.shape == (5, 2)
    interior = np.asarray(m.facet_cells[:, 1] >= 0)
    assert interior.sum() == 1
    f = int(np.nonzero(interior)[0][0])
    assert sorted(np.asarray(m.facets[f]).tolist()) == [0, 2]
    assert sorted(np.asarray(m.facet_cells[f]).tolist()) == [0, 1]
    # cell_facets[c, k] is the facet opposite local vertex k
    cells = np.asarray(m.cells)
    facets = np.asarray(m.facets)
    for c in range(2):
        for k in range(3):
            opposite = sorted(np.delete(cells[c], k).tolist())
            assert sorted(facets[int(m.cell_facets[c, k])].tolist()) == opposite
    assert jnp.array_equal(m.boundary_nodes(), jnp.arange(4))


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_structured_counts_and_volume(shape, lower, upper):
    """Kuhn triangulation: n_cells = (ndim!) prod(n), volumes positive and summing to the box volume (exact tiling)."""
    m = structured_simplex_mesh(shape, lower, upper)
    nd = len(shape)
    assert m.ndim == nd
    assert m.cells.shape == (math.factorial(nd) * math.prod(shape), nd + 1)
    assert m.nodes.shape == (math.prod(n + 1 for n in shape), nd)
    vol = _volume(lower, upper)
    v = m.measure("cell")
    assert bool(jnp.all(v > 0))
    assert_roundoff(float(jnp.sum(v)) - vol, scale=vol, n_ops=m.cells.shape[0], dtype="float64", label=f"vol_{nd}d")
    assert_roundoff(
        float(jnp.sum(m.measure("node"))) - vol,
        scale=vol,
        n_ops=4 * m.cells.shape[0],
        dtype="float64",
        label=f"lump_{nd}d",
    )
    check_simplex_mesh(m)
    assert_array_roundoff(m.nodes.min(axis=0), lower, n_ops=1, dtype="float64", label=f"lo_{nd}d")
    assert_array_roundoff(m.nodes.max(axis=0), upper, n_ops=2, dtype="float64", label=f"hi_{nd}d")


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_structured_conforming_and_boundary(shape, lower, upper):
    """Conforming mesh: every facet has 1 or 2 cells; boundary facet and node counts match the box surface."""
    m = structured_simplex_mesh(shape, lower, upper)
    nd = len(shape)
    nbf = int(jnp.sum(m.facet_cells[:, 1] < 0))
    if nd == 2:
        want_bf = 2 * (shape[0] + shape[1])
        want_bn = want_bf
    else:
        nx, ny, nz = shape
        want_bf = 4 * (nx * ny + ny * nz + nx * nz)
        want_bn = (nx + 1) * (ny + 1) * (nz + 1) - (nx - 1) * (ny - 1) * (nz - 1)
    assert nbf == want_bf
    assert m.boundary_nodes().shape == (want_bn,)
    assert bool(jnp.all(m.facet_cells[:, 0] >= 0))
    # each cell appears once per local facet: total incidences = n_cells * n_vert
    assert int(jnp.sum(m.facet_cells >= 0)) == m.cells.shape[0] * (nd + 1)
    # every boundary node lies on a wall of the box: its distance to the nearest wall is zero
    x = m.nodes[m.boundary_nodes()]
    lo, up = jnp.asarray(lower), jnp.asarray(upper)
    wall_dist = jnp.min(jnp.minimum(jnp.abs(x - lo), jnp.abs(x - up)), axis=1)
    extent = max(u - lo_ for lo_, u in zip(lower, upper, strict=True))
    assert_roundoff(float(jnp.max(wall_dist)), scale=extent, n_ops=3, dtype="float64", label=f"wall_dist_{nd}d")


@pytest.mark.parametrize(("shape", "lower", "upper"), CONFIGS)
def test_facet_normals_closure_and_divergence(shape, lower, upper):
    """Gauss law per cell: sum_k n_k = 0 and sum_k n_k . x_facet_centroid = ndim * V for the field u = x."""
    m = structured_simplex_mesh(shape, lower, upper)
    nd = len(shape)
    n = m.facet_normals()
    assert n.shape == (m.cells.shape[0], nd + 1, nd)
    scale = float(jnp.max(jnp.abs(n)))
    closure = jnp.sum(n, axis=1)
    assert_roundoff(float(jnp.max(jnp.abs(closure))), scale=scale, n_ops=8, dtype="float64", label=f"closure_{nd}d")
    xc = m.nodes[m.cells]  # (nc, nv, nd)
    fc = (jnp.sum(xc, axis=1, keepdims=True) - xc) / nd  # centroid of facet opposite vertex k
    flux = jnp.sum(n * fc, axis=(1, 2))
    vol = m.measure("cell")
    assert_array_roundoff(flux, nd * vol, n_ops=24, dtype="float64", label=f"gauss_{nd}d")


def test_facet_normals_outward():
    """Outward orientation: n_k . (x_facet - x_centroid) > 0 for every local facet of a valid mesh."""
    for m in (_tri(), _tet(), structured_simplex_mesh((2, 2, 2), (0, 0, 0), (1, 1, 1))):
        nd = m.ndim
        xc = m.nodes[m.cells]
        cen = jnp.mean(xc, axis=1, keepdims=True)
        fcent = (jnp.sum(xc, axis=1, keepdims=True) - xc) / nd
        assert bool(jnp.all(jnp.sum(m.facet_normals() * (fcent - cen), axis=-1) > 0))


def test_check_simplex_mesh_rejects_bad_meshes():
    """check_simplex_mesh raises ValueError for an inverted cell, a degenerate cell and out-of-range indices."""
    good = _tri()
    check_simplex_mesh(good)
    inverted = SimplexMesh(good.nodes, jnp.asarray([[0, 2, 1]], dtype=jnp.int32))
    with pytest.raises(ValueError, match="volume"):
        check_simplex_mesh(inverted)
    flat_nodes = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    degenerate = SimplexMesh(flat_nodes, jnp.asarray([[0, 1, 2]], dtype=jnp.int32))
    with pytest.raises(ValueError, match="volume"):
        check_simplex_mesh(degenerate)
    out_of_range = SimplexMesh(good.nodes, jnp.asarray([[0, 1, 5]], dtype=jnp.int32))
    with pytest.raises(ValueError, match="index"):
        check_simplex_mesh(out_of_range)
    negative = SimplexMesh(good.nodes, jnp.asarray([[0, 1, -1]], dtype=jnp.int32))
    with pytest.raises(ValueError, match="index"):
        check_simplex_mesh(negative)
    inverted3 = SimplexMesh(_tet().nodes, jnp.asarray([[0, 2, 1, 3]], dtype=jnp.int32))
    with pytest.raises(ValueError, match="volume"):
        check_simplex_mesh(inverted3)


def test_invalid_static_config_raises():
    """Invalid configuration raises ValueError: ndim, vertex count, non-manifold facet, bad structured args."""
    line = jnp.asarray([[0.0], [1.0]])
    with pytest.raises(ValueError, match="ndim"):
        SimplexMesh(line, jnp.asarray([[0, 1]], dtype=jnp.int32))
    with pytest.raises(ValueError, match="vertices"):
        SimplexMesh(_tri().nodes, jnp.asarray([[0, 1, 2, 0]], dtype=jnp.int32))
    with pytest.raises((ValueError, TypeCheckError)):  # the typecheck hook may reject the float dtype first
        SimplexMesh(_tri().nodes, jnp.asarray([[0.0, 1.0, 2.0]]))
    nodes = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]])
    three_on_edge = jnp.asarray([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=jnp.int32)
    with pytest.raises(ValueError, match="more than two"):
        SimplexMesh(nodes, three_on_edge)
    with pytest.raises(ValueError, match="shape"):
        structured_simplex_mesh((4,), (0.0,), (1.0,))
    with pytest.raises(ValueError, match="shape"):
        structured_simplex_mesh((2, 0), (0.0, 0.0), (1.0, 1.0))
    with pytest.raises(ValueError, match="upper"):
        structured_simplex_mesh((2, 2), (0.0, 0.0), (1.0, 0.0))
    with pytest.raises(ValueError, match="length"):
        structured_simplex_mesh((2, 2), (0.0,), (1.0, 1.0))


def test_unsupported_location_raises():
    """Locations other than node and cell are rejected by coordinates and measure."""
    m = _tri()
    for loc in ("face0", "particle", "dof"):
        with pytest.raises(ValueError, match="location"):
            m.coordinates(loc)
        with pytest.raises(ValueError, match="location"):
            m.measure(loc)


def test_construction_inside_jit_raises():
    """Connectivity is static: building a SimplexMesh from traced arrays raises ValueError."""
    tri = _tri()

    def build(nodes, cells):
        return SimplexMesh(nodes, cells).measure("cell")

    with pytest.raises(ValueError, match="concrete"):
        jax.jit(build)(tri.nodes, tri.cells)
    with pytest.raises(ValueError, match="concrete"):
        jax.jit(lambda x: build(x, tri.cells))(tri.nodes)


def test_jit_vmap_dtype_and_no_retrace():
    """Jit == eager, filter_vmap over batched nodes, float32 stays float32, and one trace for repeated calls."""
    m = structured_simplex_mesh((2, 2, 1), (0, 0, 0), (1, 2, 1))

    def geometry(mm):
        return (mm.measure("cell"), mm.facet_normals(), mm.measure("node"), mm.coordinates("cell"))

    eager = geometry(m)
    jitted = eqx.filter_jit(geometry)(m)
    for i, (a, b) in enumerate(zip(jitted, eager, strict=True)):
        assert_array_roundoff(a, b, n_ops=24, dtype="float64", label=f"jit_eager_{i}")

    batch = jnp.stack([m.nodes, 2.0 * m.nodes])
    mb = eqx.tree_at(lambda mm: mm.nodes, m, batch)
    axes = eqx.tree_at(lambda mm: mm.nodes, jax.tree_util.tree_map(lambda _: None, m), 0, is_leaf=lambda x: x is None)
    vols = eqx.filter_vmap(lambda mm: mm.measure("cell"), in_axes=(axes,))(mb)
    assert vols.shape == (2, m.cells.shape[0])
    assert_array_roundoff(vols[1], 8.0 * vols[0], n_ops=12, dtype="float64", label="vmap_scaling")

    m32 = SimplexMesh(m.nodes.astype(jnp.float32), m.cells)
    assert m32.coordinates("cell").dtype == jnp.float32
    assert m32.measure("cell").dtype == jnp.float32
    assert m32.measure("node").dtype == jnp.float32
    assert m32.facet_normals().dtype == jnp.float32
    assert m32.cells.dtype == m.cells.dtype

    @eqx.debug.assert_max_traces(max_traces=1)
    def body(mm):
        return mm.measure("cell")

    step = eqx.filter_jit(body)
    for _ in range(3):
        out = step(m)
    assert_array_roundoff(out, eager[0], n_ops=12, dtype="float64", label="retrace_volumes")


def test_check_grads_geometry():
    """check_grads (order 2, fwd and rev) of cell volumes, normals and lumped weights w.r.t. node coordinates."""
    for m in (_tri(), _tet(), _square()):

        def vols(x, mm=m):
            return eqx.tree_at(lambda q: q.nodes, mm, x).measure("cell")

        def nrm(x, mm=m):
            return eqx.tree_at(lambda q: q.nodes, mm, x).facet_normals()

        def lump(x, mm=m):
            return eqx.tree_at(lambda q: q.nodes, mm, x).measure("node")

        check_grads(vols, (m.nodes,), order=2, modes=["fwd", "rev"])
        check_grads(nrm, (m.nodes,), order=2, modes=["fwd", "rev"])
        check_grads(lump, (m.nodes,), order=2, modes=["fwd", "rev"])


def test_volume_gradient_closed_form():
    """d(area)/d(node) for the unit triangle: rows (-1/2,-1/2), (1/2,0), (0,1/2) (half the rotated opposite edge)."""
    m = _tri()
    g = jax.grad(lambda x: eqx.tree_at(lambda q: q.nodes, m, x).measure("cell")[0])(m.nodes)
    want = np.array([[-0.5, -0.5], [0.5, 0.0], [0.0, 0.5]])
    assert_array_roundoff(g, want, n_ops=4, dtype="float64", label="area_gradient")


def test_mesh_field_transforms():
    """Field on SimplexMesh: pytree round trip (6 leaves), filter_jit, filter_vmap, filter_grad and inner products."""
    m = structured_simplex_mesh((3, 2), (0.0, 0.0), (3.0, 2.0))
    fc = F.from_function(m, "cell", lambda x: x[..., :1] + 2.0 * x[..., 1:], ("u",))
    fn = F.from_function(m, "node", lambda x: x, ("x", "y"))
    assert fc.data.shape == (m.cells.shape[0], 1)
    assert fn.data.shape == (m.nodes.shape[0], 2)
    with pytest.raises(ValueError, match="point shape"):
        F.make_field(jnp.ones((5, 1)), m, "node", ("u",))
    with pytest.raises(ValueError, match="location"):
        F.make_field(jnp.ones((3, 1)), m, "face0", ("u",))

    leaves, treedef = jax.tree_util.tree_flatten(fc)
    assert len(leaves) == 6  # data, nodes, cells, facets, cell_facets, facet_cells
    back = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(back, Field)
    assert isinstance(back.domain, SimplexMesh)
    assert back.location == "cell"
    assert back.names == ("u",)
    assert jnp.array_equal(back.domain.cells, m.cells)
    assert jnp.array_equal(back.domain.facet_cells, m.facet_cells)
    assert jnp.array_equal(back.data, fc.data)

    # int of 1 over [0,3]x[0,2] = 6; int of (x + 2y) = 9 + 12 = 21 (centroid rule is exact for linear fields)
    one = F.with_data(fc, jnp.ones_like(fc.data))
    assert_roundoff(float(F.inner(one, one)) - 6.0, scale=6.0, n_ops=12, dtype="float64", label="field_area")
    assert_roundoff(float(F.inner(fc, one)) - 21.0, scale=21.0, n_ops=36, dtype="float64", label="field_moment")
    assert_roundoff(float(F.norm(one, "l2")) ** 2 - 6.0, scale=6.0, n_ops=14, dtype="float64", label="field_l2_sq")

    out = eqx.filter_jit(lambda a, b: F.axpy(2.0, a, b))(fc, fc)
    assert_array_roundoff(out.data, 3.0 * fc.data, n_ops=2, dtype="float64", label="mesh_jit_axpy")
    assert jnp.array_equal(out.domain.cell_facets, m.cell_facets)

    mb = eqx.tree_at(lambda f: f.data, fc, jnp.stack([fc.data, 3.0 * fc.data]))
    axes = eqx.tree_at(lambda f: f.data, jax.tree_util.tree_map(lambda _: None, fc), 0, is_leaf=lambda x: x is None)
    got = eqx.filter_vmap(lambda f: F.inner(f, f), in_axes=(axes,))(mb)
    base = float(F.inner(fc, fc))
    assert_array_roundoff(got, np.array([base, 9.0 * base]), n_ops=40, dtype="float64", label="mesh_vmap_inner")

    g = eqx.filter_grad(lambda f: F.inner(f, f))(fc)
    assert g.domain.cells is None  # integer leaves are non-differentiable
    assert g.domain.facet_cells is None
    want = 2.0 * m.measure("cell")[:, None] * fc.data  # d<u,u>/du = 2 m u
    assert_array_roundoff(g.data, want, n_ops=3, dtype="float64", label="mesh_grad_inner")

    other = structured_simplex_mesh((2, 2), (0.0, 0.0), (2.0, 2.0))
    fo = F.from_function(other, "cell", lambda x: x[..., :1], ("u",))
    with pytest.raises(ValueError, match="domain mismatch"):
        F.add(fc, fo)
