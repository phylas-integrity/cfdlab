"""Red (1 to 4) refinement of triangle meshes and the seeded Delaunay mesh of the unit square.

Discretization
    ``red_refine`` splits every triangle ``(a, b, c)`` at its edge midpoints ``m_ab, m_bc, m_ca`` into
    the corner children ``(a, m_ab, m_ca)``, ``(m_ab, b, m_bc)``, ``(m_ca, m_bc, c)`` and the middle
    child ``(m_ab, m_bc, m_ca)``, all with the parent's orientation. New node ids follow the mesh
    vertices in ``numpy.unique`` order of the sorted vertex pairs of the edges; the children of cell
    ``k`` are cells ``4k`` to ``4k + 3``. ``delaunay_box_mesh`` triangulates ``n_boundary`` equally
    spaced points per side of the unit square (each side owns its first corner, so corners appear
    once) and ``n_interior`` points ``0.1 + 0.8 U[0, 1)^2`` from ``numpy.random.default_rng(seed)``
    with ``scipy.spatial.Delaunay``; cells are reoriented counterclockwise.
Design order
    Not applicable (geometry). Red refinement halves every edge, so ``h`` halves exactly up to the
    rounding of the midpoints, and the children are similar to the parent (shape regularity kept).
AD modes
    None: setup-time NumPy (``SimplexMesh`` connectivity is static and cannot be built inside a
    trace). The returned node coordinates are a differentiable leaf of the new mesh.
Invariants
    Children areas equal parent area / 4; conformity (every edge in at most two cells); the refined
    mesh has ``n_nodes + n_edges`` nodes, ``2 n_edges + 3 n_cells`` edges and twice the boundary
    edges; parent nodes keep their ids and coordinates bitwise.
Limitations
    Triangles only (``# PHASE2:`` tetrahedral red refinement); uniform refinement only (no local
    refinement or green closure). ``delaunay_box_mesh`` is the unit square only.

References
----------
- R. E. Bank, A. H. Sherman, A. Weiser, Refinement algorithms and data structures for regular local
  mesh refinement, in Scientific Computing (IMACS), North-Holland, 1983, pp. 3-17 (no DOI).
- S. C. Brenner, L. R. Scott, The Mathematical Theory of Finite Element Methods, 3rd ed., Springer,
  2008, doi:10.1007/978-0-387-75934-0.
"""

import jax.numpy as jnp
import numpy as np
import scipy.spatial

from cfdlab.meshes.simplex import SimplexMesh

__all__ = ["delaunay_box_mesh", "red_refine"]


def red_refine(mesh: SimplexMesh) -> SimplexMesh:
    """Refine every triangle into four by its edge midpoints.

    Parameters
    ----------
    mesh : SimplexMesh
        Triangle mesh (``ndim = 2``) with concrete arrays.

    Returns
    -------
    SimplexMesh
        Mesh with ``n_nodes + n_edges`` nodes (parent nodes first, then edge midpoints) and
        ``4 n_cells`` cells, node dtype and cell dtype of ``mesh``.

    Raises
    ------
    ValueError
        If ``mesh`` is not a triangle mesh (``ndim != 2``).

    Notes
    -----
    ``x_{m_ab} = (x_a + x_b) / 2``. Each child has area ``A / 4`` and edges half of the parent's.

    Examples
    --------
    >>> from cfdlab.meshes.simplex import structured_simplex_mesh
    >>> red_refine(structured_simplex_mesh((1, 1), (0.0, 0.0), (1.0, 1.0))).cells.shape
    (8, 3)
    """
    if mesh.ndim != 2:
        raise ValueError(f"red_refine needs a triangle mesh (ndim = 2), got ndim={mesh.ndim}")
    x = np.asarray(mesh.nodes)
    cells = np.asarray(mesh.cells)
    n_nodes = x.shape[0]
    pairs = np.stack([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]], axis=1)  # (n_cells, 3, 2)
    keys = np.sort(pairs, axis=-1).reshape(-1, 2)
    edges, inverse = np.unique(keys, axis=0, return_inverse=True)
    mid = (n_nodes + inverse.reshape(-1, 3)).astype(cells.dtype)  # m_ab, m_bc, m_ca per cell
    a, b, c = cells[:, 0], cells[:, 1], cells[:, 2]
    m_ab, m_bc, m_ca = mid[:, 0], mid[:, 1], mid[:, 2]
    children = np.stack(
        [
            np.stack([a, m_ab, m_ca], axis=1),
            np.stack([m_ab, b, m_bc], axis=1),
            np.stack([m_ca, m_bc, c], axis=1),
            np.stack([m_ab, m_bc, m_ca], axis=1),
        ],
        axis=1,
    ).reshape(-1, 3)
    midpoints = 0.5 * (x[edges[:, 0]] + x[edges[:, 1]])
    nodes = np.concatenate([x, midpoints.astype(x.dtype)], axis=0)
    return SimplexMesh(jnp.asarray(nodes, dtype=mesh.nodes.dtype), jnp.asarray(children, dtype=mesh.cells.dtype))


def delaunay_box_mesh(n_boundary: int, n_interior: int, seed: int) -> SimplexMesh:
    """Return a seeded Delaunay triangulation of the unit square.

    Parameters
    ----------
    n_boundary : int
        Equally spaced points per side (spacing ``1 / n_boundary``; each side owns its first corner),
        ``n_boundary >= 1``. Boundary nodes are ``0 .. 4 n_boundary - 1``, counterclockwise from the
        origin.
    n_interior : int
        Interior points ``0.1 + 0.8 U[0, 1)^2`` (node ids after the boundary), ``n_interior >= 0``.
    seed : int
        Seed of ``numpy.random.default_rng``.

    Returns
    -------
    SimplexMesh
        Counterclockwise triangles in the default float dtype.

    Raises
    ------
    ValueError
        If ``n_boundary < 1`` or ``n_interior < 0``.

    Notes
    -----
    For ``N`` points of which ``B`` lie on the convex hull, a triangulation has ``2N - B - 2``
    triangles (Euler). ``delaunay_box_mesh(6, 14, 3)`` has 50 cells and ``h = 0.3812`` (the
    unstructured family of P07-C03, refined by ``red_refine``).

    Examples
    --------
    >>> delaunay_box_mesh(6, 14, 3).cells.shape
    (50, 3)
    """
    n_boundary, n_interior, seed = int(n_boundary), int(n_interior), int(seed)
    if n_boundary < 1:
        raise ValueError(f"n_boundary={n_boundary} must be >= 1")
    if n_interior < 0:
        raise ValueError(f"n_interior={n_interior} must be >= 0")
    t = np.arange(n_boundary) / n_boundary
    zero, one = np.zeros(n_boundary), np.ones(n_boundary)
    sides = [
        np.stack([t, zero], axis=1),
        np.stack([one, t], axis=1),
        np.stack([1.0 - t, one], axis=1),
        np.stack([zero, 1.0 - t], axis=1),
    ]
    rng = np.random.default_rng(seed)
    interior = 0.1 + 0.8 * rng.random((n_interior, 2))
    pts = np.concatenate([*sides, interior], axis=0)
    tri = np.asarray(scipy.spatial.Delaunay(pts).simplices, dtype=np.int64)
    e1 = pts[tri[:, 1]] - pts[tri[:, 0]]
    e2 = pts[tri[:, 2]] - pts[tri[:, 0]]
    neg = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] < 0.0
    tri[neg] = tri[neg][:, [0, 2, 1]]
    return SimplexMesh(jnp.asarray(pts, dtype=jnp.result_type(float)), jnp.asarray(tri))
