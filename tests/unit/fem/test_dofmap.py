"""Unit tests for cfdlab.fem.dofmap.DofMap (global P1, P2, Q1, Q2 numbering on Phase 01 meshes)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.bc.weak import boundary_node_indices
from cfdlab.fem.dofmap import DofMap
from cfdlab.fem.elements import LagrangeElement
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.meshes.refine import delaunay_box_mesh
from cfdlab.meshes.simplex import SimplexMesh, structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

ELEMENTS = [("triangle", 1), ("triangle", 2), ("quadrilateral", 1), ("quadrilateral", 2)]
SHAPE = (3, 2)


def _mesh(cell, kind="structured", dtype=jnp.float64):
    if kind == "unstructured":
        return delaunay_box_mesh(6, 14, 3)
    make = structured_simplex_mesh if cell == "triangle" else structured_quad_mesh
    m = make(SHAPE, (0.0, 0.0), (1.5, 1.0))
    return eqx.tree_at(lambda t: t.nodes, m, m.nodes.astype(dtype))


def _meshes(cell):
    kinds = ["structured", "unstructured"] if cell == "triangle" else ["structured"]
    return [_mesh(cell, k) for k in kinds]


def _mapped_reference_nodes(mesh, element):
    """Images of the reference nodes under the affine (P1) or bilinear (Q1) map of every cell (subparametric)."""
    geo = LagrangeElement(element.cell, 1)
    shape = np.asarray(geo.basis(element.nodes()))  # (n_loc, n_vert)
    x = np.asarray(mesh.nodes)[np.asarray(mesh.cells)]  # (n_cells, n_vert, 2)
    return np.einsum("lv,cvd->cld", shape, x)


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_dof_coordinates_are_mapped_reference_nodes(cell, p):
    """Local order of section 2.2: dof_coordinates[cell_dofs[c, l]] is the image of reference node l of cell c.

    This is the Kronecker consistency of the global map with LagrangeElement.nodes() (Ciarlet's unisolvence).
    """
    element = LagrangeElement(cell, p)
    for mesh in _meshes(cell):
        dm = DofMap(mesh, element)
        got = np.asarray(dm.dof_coordinates)[np.asarray(dm.cell_dofs)]
        assert dm.cell_dofs.shape == (mesh.cells.shape[0], element.n_local())
        assert_array_roundoff(
            got, _mapped_reference_nodes(mesh, element), n_ops=4, dtype="float64", label=f"dofmap.{cell}{p}"
        )


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_counts_and_unique_coordinates(cell, p):
    """n_dofs = (p N_x + 1)(p N_y + 1) on a structured box, every dof used, coordinates pairwise distinct."""
    dm = DofMap(_mesh(cell), LagrangeElement(cell, p))
    assert dm.n_dofs == (p * SHAPE[0] + 1) * (p * SHAPE[1] + 1)
    assert dm.dof_coordinates.shape == (dm.n_dofs, 2)
    assert np.array_equal(np.unique(np.asarray(dm.cell_dofs)), np.arange(dm.n_dofs))
    lattice = np.round(np.asarray(dm.dof_coordinates) * 2 * SHAPE[1] / 1.0).astype(int)
    assert np.unique(lattice, axis=0).shape[0] == dm.n_dofs


def test_hand_values_p2_triangle():
    """One cell (0,0), (1,0), (0,1): P2 dofs are the vertices then the edge midpoints in facet order (np.unique)."""
    mesh = SimplexMesh(jnp.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), jnp.asarray([[0, 1, 2]]))
    dm = DofMap(mesh, LagrangeElement("triangle", 2))
    # facets in np.unique order of sorted pairs: (0,1) -> 3, (0,2) -> 4, (1,2) -> 5;
    # local edges (0,1), (1,2), (2,0) -> global 3, 5, 4
    assert np.array_equal(np.asarray(dm.cell_dofs), [[0, 1, 2, 3, 5, 4]])
    want = [[0, 0], [1, 0], [0, 1], [0.5, 0], [0, 0.5], [0.5, 0.5]]
    assert np.array_equal(np.asarray(dm.dof_coordinates), want)
    assert np.array_equal(np.asarray(dm.boundary_dofs), np.arange(6))
    cells, local = dm.boundary_facets()
    assert np.array_equal(np.asarray(cells), [0, 0, 0])
    assert np.array_equal(np.asarray(local), [2, 1, 0])  # facet (0,1) omits vertex 2, (0,2) omits 1, (1,2) omits 0


def test_hand_values_q2():
    """One square cell: Q2 dofs are 4 vertices, 4 edge midpoints (facet order), then the centre (id 8)."""
    mesh = structured_quad_mesh((1, 1), (0.0, 0.0), (1.0, 1.0))
    dm = DofMap(mesh, LagrangeElement("quadrilateral", 2))
    assert dm.n_dofs == 9
    assert np.array_equal(np.asarray(dm.cell_dofs)[0, 8], 8)
    assert np.array_equal(np.asarray(dm.dof_coordinates)[8], [0.5, 0.5])
    assert np.array_equal(np.asarray(dm.boundary_dofs), np.arange(8))


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_boundary_dofs(cell, p):
    """The boundary_dofs set is sorted and holds exactly the dofs on the box boundary, 2 p (N_x + N_y) on a box."""
    for mesh in _meshes(cell):
        dm = DofMap(mesh, LagrangeElement(cell, p))
        b = np.asarray(dm.boundary_dofs)
        x = np.asarray(dm.dof_coordinates)
        on = np.flatnonzero(np.any((x == 0.0) | (x == x.max(axis=0)), axis=1))
        assert np.array_equal(b, on)
        assert bool(np.all(np.diff(b) > 0))
    dm = DofMap(_mesh(cell), LagrangeElement(cell, p))
    assert dm.boundary_dofs.size == 2 * p * (SHAPE[0] + SHAPE[1])


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_vertex_boundary_matches_bc_weak(cell, p):
    """The vertex subset of boundary_dofs equals cfdlab.bc.weak.boundary_node_indices(mesh) exactly."""
    for mesh in _meshes(cell):
        dm = DofMap(mesh, LagrangeElement(cell, p))
        vertices = dm.boundary_dofs[dm.boundary_dofs < mesh.nodes.shape[0]]
        assert bool(jnp.array_equal(vertices, boundary_node_indices(mesh)))


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_boundary_facets(cell, p):
    """The (cell, local facet) pairs name every boundary facet once; their dofs are exactly boundary_dofs.

    Simplex local facet k omits local vertex k (Phase 01); quadrilateral local facet k is the edge (k, k + 1).
    """
    element = LagrangeElement(cell, p)
    if cell == "triangle":  # facet k omits vertex k; its edge dof is local edge (k+1, k+2), index 3 + (k + 1) % 3
        on_facet = [[v for v in range(3) if v != k] + ([3 + (k + 1) % 3] if p == 2 else []) for k in range(3)]
    else:
        on_facet = [[k, (k + 1) % 4] + ([4 + k] if p == 2 else []) for k in range(4)]
    for mesh in _meshes(cell):
        dm = DofMap(mesh, element)
        cells, local = (np.asarray(a) for a in dm.boundary_facets())
        n_bf = int(np.sum(np.asarray(mesh.facet_cells)[:, 1] < 0))
        assert cells.shape == (n_bf,)
        assert local.shape == (n_bf,)
        facet_ids = np.asarray(mesh.cell_facets)[cells, local]
        assert np.unique(facet_ids).size == n_bf
        assert bool(np.all(np.asarray(mesh.facet_cells)[facet_ids, 1] < 0))
        dofs = np.concatenate([np.asarray(dm.cell_dofs)[c, on_facet[k]] for c, k in zip(cells, local, strict=True)])
        assert np.array_equal(np.unique(dofs), np.asarray(dm.boundary_dofs))


def test_p2_edge_dofs_follow_cell_facets():
    """P2 edge (0,1), (1,2), (2,0) has global id n_vertices + cell_facets[c, [2, 0, 1]] (contract section 3.3)."""
    mesh = _mesh("triangle", "unstructured")
    dm = DofMap(mesh, LagrangeElement("triangle", 2))
    want = mesh.nodes.shape[0] + np.asarray(mesh.cell_facets)[:, [2, 0, 1]]
    assert np.array_equal(np.asarray(dm.cell_dofs)[:, 3:], want)
    assert np.array_equal(np.asarray(dm.cell_dofs)[:, :3], np.asarray(mesh.cells))


def test_q2_numbering_vertices_edges_centres():
    """Q2: vertices, then n_vertices + cell_facets[c, k] for edge (k, k+1), then n_vertices + n_facets + c."""
    mesh = _mesh("quadrilateral")
    dm = DofMap(mesh, LagrangeElement("quadrilateral", 2))
    nv, nfac = mesh.nodes.shape[0], mesh.facets.shape[0]
    cd = np.asarray(dm.cell_dofs)
    assert np.array_equal(cd[:, :4], np.asarray(mesh.cells))
    assert np.array_equal(cd[:, 4:8], nv + np.asarray(mesh.cell_facets))
    assert np.array_equal(cd[:, 8], nv + nfac + np.arange(mesh.cells.shape[0]))
    assert dm.n_dofs == nv + nfac + mesh.cells.shape[0]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_dtypes(cell, p, dtype):
    """Coordinates keep the node dtype (float32 stays float32); index arrays keep the cell index dtype."""
    mesh = _mesh(cell, dtype=dtype)
    dm = DofMap(mesh, LagrangeElement(cell, p))
    assert dm.dof_coordinates.dtype == dtype
    assert dm.cell_dofs.dtype == mesh.cells.dtype
    assert dm.boundary_dofs.dtype == mesh.cells.dtype
    assert all(a.dtype == mesh.cells.dtype for a in dm.boundary_facets())


def test_gather_inside_jit_and_no_retrace():
    """A DofMap closed over in jit gathers u[cell_dofs] like eager code, with one trace for repeated calls."""
    dm = DofMap(_mesh("triangle"), LagrangeElement("triangle", 2))

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def gather(u):
        return u[dm.cell_dofs]

    u = jnp.arange(dm.n_dofs, dtype=jnp.float64)
    assert bool(jnp.array_equal(gather(u), u[dm.cell_dofs]))
    assert bool(jnp.array_equal(gather(2.0 * u), 2.0 * u[dm.cell_dofs]))


def test_traced_mesh_raises():
    """The map is built in NumPy from concrete connectivity: construction under jit raises ValueError."""
    mesh = _mesh("triangle")

    @eqx.filter_jit
    def build(m):
        return DofMap(m, LagrangeElement("triangle", 1)).cell_dofs

    with pytest.raises(ValueError, match="concrete"):
        build(mesh)


@pytest.mark.parametrize(
    ("make", "element", "match"),
    [
        (lambda: structured_simplex_mesh((1, 1, 1), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), ("triangle", 1), "ndim"),
        (lambda: structured_quad_mesh((1, 1, 1), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), ("quadrilateral", 1), "ndim"),
        (lambda: structured_simplex_mesh((2, 2), (0.0, 0.0), (1.0, 1.0)), ("quadrilateral", 1), "cell"),
        (lambda: structured_quad_mesh((2, 2), (0.0, 0.0), (1.0, 1.0)), ("triangle", 2), "cell"),
    ],
)
def test_invalid_config_raises(make, element, match):
    """Mesh ndim != 2 and a cell type / element mismatch raise ValueError naming the field."""
    with pytest.raises(ValueError, match=match):
        DofMap(make(), LagrangeElement(*element))
