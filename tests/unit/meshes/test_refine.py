"""cfdlab.meshes.refine: red (1 to 4) refinement of triangle meshes and the seeded Delaunay box mesh."""

import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.meshes.refine import delaunay_box_mesh, red_refine
from cfdlab.meshes.simplex import SimplexMesh, check_simplex_mesh, structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def _h(mesh):
    """Maximum edge length over the mesh facets (the h of section 2.2 for the unstructured family)."""
    x = np.asarray(mesh.nodes)
    f = np.asarray(mesh.facets)
    return float(np.max(np.linalg.norm(x[f[:, 0]] - x[f[:, 1]], axis=1)))


def _areas(mesh):
    """Signed triangle areas det(x1 - x0, x2 - x0) / 2 in NumPy float64."""
    x = np.asarray(mesh.nodes)[np.asarray(mesh.cells)]
    e1, e2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    return 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])


def _n_boundary_facets(mesh):
    return int(np.sum(np.asarray(mesh.facet_cells)[:, 1] < 0))


def test_red_refine():
    """Red refinement (Bank, Sherman and Weiser 1983): child area = parent / 4, conformity, h halves.

    The unstructured family of P07-C03 has 50, 200, 800, 3200, 12800 cells (section 3.10).
    """
    mesh = delaunay_box_mesh(6, 14, 3)
    counts = [int(mesh.cells.shape[0])]
    hs = [_h(mesh)]
    for _ in range(4):
        fine = red_refine(mesh)
        parent = _areas(mesh)
        child = _areas(fine).reshape(-1, 4)
        assert np.all(child > 0.0)
        assert int(np.max(np.asarray(fine.cells))) == fine.nodes.shape[0] - 1
        err = float(np.max(np.abs(child - parent[:, None] / 4.0)))
        assert_roundoff(err, scale=float(np.max(parent)), n_ops=4, dtype="float64", label=f"red_area_{counts[-1]}")
        assert fine.nodes.shape[0] == mesh.nodes.shape[0] + mesh.facets.shape[0]
        assert fine.facets.shape[0] == 2 * mesh.facets.shape[0] + 3 * mesh.cells.shape[0]
        assert _n_boundary_facets(fine) == 2 * _n_boundary_facets(mesh)
        assert int(np.max(np.sum(np.asarray(fine.facet_cells) >= 0, axis=1))) <= 2
        assert np.array_equal(np.asarray(fine.nodes[: mesh.nodes.shape[0]]), np.asarray(mesh.nodes))
        hs.append(_h(fine))
        assert_roundoff(abs(hs[-1] - hs[-2] / 2.0), scale=hs[-2], n_ops=4, dtype="float64", label="red_h_halves")
        counts.append(int(fine.cells.shape[0]))
        mesh = fine
    assert counts == [50, 200, 800, 3200, 12800]


def test_red_refine_hand_values():
    """Hand case: the unit right triangle gives the three corner children and the middle child, orientation kept."""
    nodes = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    tri = SimplexMesh(nodes, jnp.asarray([[0, 1, 2]], dtype=jnp.int32))
    fine = red_refine(tri)
    # edges in numpy.unique order of sorted pairs: (0,1) -> 3, (0,2) -> 4, (1,2) -> 5
    want_nodes = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5]]
    assert np.array_equal(np.asarray(fine.nodes), want_nodes)
    assert np.array_equal(np.asarray(fine.cells), [[0, 3, 4], [3, 1, 5], [4, 5, 2], [3, 5, 4]])
    assert np.all(np.asarray(fine.measure("cell")) == 0.125)


def test_red_refine_dtype_and_area():
    """float32 nodes stay float32 and int cell dtype is kept; total area is preserved (sum of children)."""
    m = structured_simplex_mesh((3, 2), (0.0, -1.0), (1.5, 1.0))
    m32 = SimplexMesh(m.nodes.astype(jnp.float32), m.cells)
    f32 = red_refine(m32)
    assert f32.nodes.dtype == jnp.float32
    assert f32.cells.dtype == m.cells.dtype
    fine = red_refine(m)
    assert fine.nodes.dtype == jnp.float64
    area = float(jnp.sum(fine.measure("cell")))
    assert_roundoff(abs(area - 3.0), scale=3.0, n_ops=int(fine.cells.shape[0]), dtype="float64", label="red_total")


def test_delaunay_box_mesh():
    """Seeded Delaunay mesh of the unit square (section 3.10): structure, area 1, h_0 = 0.3812, determinism.

    4 n_boundary boundary edges, positive cells, interior points in [0.1, 0.9]^2, Euler count 2 N - B - 2 cells.
    """
    mesh = delaunay_box_mesh(6, 14, 3)
    check_simplex_mesh(mesh)
    x = np.asarray(mesh.nodes)
    assert x.shape == (24 + 14, 2)
    assert mesh.nodes.dtype == jnp.float64
    assert mesh.cells.shape == (50, 3)
    assert _n_boundary_facets(mesh) == 24
    assert np.array_equal(np.sort(np.asarray(mesh.boundary_nodes())), np.arange(24))
    on_box = (x[:24] == 0.0) | (x[:24] == 1.0)
    assert np.all(np.any(on_box, axis=1))
    assert np.all((x[24:] >= 0.1) & (x[24:] <= 0.9))
    area = float(jnp.sum(mesh.measure("cell")))
    assert_roundoff(abs(area - 1.0), scale=1.0, n_ops=50, dtype="float64", label="delaunay_area")
    assert f"{_h(mesh):.4f}" == "0.3812"
    again = delaunay_box_mesh(6, 14, 3)
    assert np.array_equal(np.asarray(again.cells), np.asarray(mesh.cells))
    assert np.array_equal(np.asarray(again.nodes), x)
    other = delaunay_box_mesh(6, 14, 4)
    assert not np.array_equal(np.asarray(other.nodes), x)


def test_delaunay_box_mesh_small_and_int_counts():
    """n_boundary = 1 gives the 4 corners; n_interior = 0 gives a boundary-only mesh (Euler: N - 2 cells)."""
    m = delaunay_box_mesh(1, 0, 0)
    assert m.nodes.shape == (4, 2)
    assert m.cells.shape == (2, 3)
    check_simplex_mesh(m)
    m2 = delaunay_box_mesh(3, 0, 0)
    assert m2.cells.shape == (10, 3)
    check_simplex_mesh(m2)
    assert_array_roundoff(jnp.sum(m2.measure("cell")), 1.0, n_ops=10, dtype="float64", label="delaunay_small")


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: red_refine(structured_simplex_mesh((1, 1, 1), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), "triangle"),
        (lambda: delaunay_box_mesh(0, 4, 0), "n_boundary"),
        (lambda: delaunay_box_mesh(3, -1, 0), "n_interior"),
    ],
    ids=["red_tetrahedra", "n_boundary_0", "n_interior_negative"],
)
def test_invalid_config_raises(call, match):
    """ValueError rules of section 2.2: red_refine needs a triangle mesh; n_boundary >= 1; n_interior >= 0."""
    with pytest.raises(ValueError, match=match):
        call()


def test_quad_mesh_rejected():
    """red_refine is annotated SimplexMesh: a QuadMesh is rejected before refinement (type contract)."""
    q = structured_quad_mesh((1, 1), (0.0, 0.0), (1.0, 1.0))
    with pytest.raises(TypeCheckError):
        red_refine(q)
