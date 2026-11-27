"""Global degree-of-freedom numbering for P1, P2 (triangles) and Q1, Q2 (quadrilaterals) on Phase 01 meshes.

Discretization
    Continuous Lagrange spaces: a dof is shared by every cell that contains its node. Global numbering (contract
    section 2.2): mesh vertices first (Phase 01 node ids), then one dof per unique edge in the ``numpy.unique``
    order of the sorted vertex pairs (which is the Phase 01 facet order, so edge dof ``= n_vertices + facet id``),
    then one dof per cell (the Q2 centre). Local order: P1 vertices 0, 1, 2; P2 vertices then the midpoints of the
    local edges ``(0,1), (1,2), (2,0)``, which are the facets opposite local vertices 2, 0, 1
    (``n_vertices + cell_facets[c, [2, 0, 1]]``); Q1 vertices 0..3; Q2 vertices, the midpoints of edges
    ``(k, k+1)`` (``n_vertices + cell_facets[c, k]``), then the centre. Dof coordinates are the images of the
    reference nodes under the straight-sided (affine or bilinear) cell map: vertices, edge midpoints and the
    vertex mean.
Design order
    Not applicable (combinatorics only; coordinates are exact up to one rounding of a midpoint).
AD modes
    None claimed: the map is built in NumPy from concrete arrays at construction (as
    ``cfdlab.bc.weak.boundary_node_indices``); inside ``jit`` it is closed over. ``dof_coordinates`` are a
    setup-time copy and do not track later changes of ``mesh.nodes`` (``cfdlab.fem.space`` recomputes geometry
    from the nodes in every traced call).
Invariants
    Every dof belongs to some cell; dof coordinates are pairwise distinct on a valid mesh; the image of reference
    node ``l`` of cell ``c`` is ``dof_coordinates[cell_dofs[c, l]]``; ``boundary_dofs`` is sorted and its vertex
    subset equals ``boundary_node_indices(mesh)``.
Limitations
    2D only (``# PHASE2:`` tetrahedra and hexahedra); degrees 1 and 2; unused mesh nodes still receive a vertex
    dof; construction under ``jit`` raises ValueError.

References
----------
- T. J. R. Hughes, The Finite Element Method: Linear Static and Dynamic Finite Element Analysis, Dover, 2000,
  ch. 3 (ISBN 978-0-486-41181-1, no DOI).
- S. C. Brenner, L. R. Scott, The Mathematical Theory of Finite Element Methods, 3rd ed., Springer, 2008,
  doi:10.1007/978-0-387-75934-0.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from cfdlab.fem.elements import LagrangeElement
from cfdlab.meshes.quad import QuadMesh
from cfdlab.meshes.simplex import SimplexMesh

__all__ = ["DofMap"]

_TRI_EDGE_FACETS = [2, 0, 1]  # local edges (0,1), (1,2), (2,0) are the facets opposite vertices 2, 0, 1


def _concrete(name: str, a: Array) -> np.ndarray:
    try:
        return np.asarray(a)
    except jax.errors.TracerArrayConversionError as err:
        raise ValueError(f"DofMap needs a concrete mesh: {name} is traced (build the map outside jit)") from err


class DofMap(eqx.Module):
    """Final. Global dof numbering of a Lagrange element on a 2D simplex or quadrilateral mesh.

    Parameters
    ----------
    mesh : SimplexMesh or QuadMesh
        Phase 01 mesh with ``ndim = 2`` and concrete arrays.
    element : LagrangeElement
        Reference element; ``cell`` must match the mesh ("triangle" for ``SimplexMesh``, "quadrilateral" for
        ``QuadMesh``).

    Attributes
    ----------
    cell_dofs : Array of shape ``(n_cells, n_loc)``
        Global dof of each local dof, in the local order of the element (dtype of ``mesh.cells``).
    dof_coordinates : Array of shape ``(n_dofs, 2)``
        Node of each dof (dtype of ``mesh.nodes``).
    boundary_dofs : Array of shape ``(n_bnd,)``
        Sorted dofs on boundary facets (vertices and edge midpoints).
    n_dofs : int
        Number of global dofs (static).

    Raises
    ------
    ValueError
        If ``mesh.ndim != 2``, the element cell type does not match the mesh, or the mesh arrays are traced.

    Notes
    -----
    ``n_dofs = n_v`` (P1, Q1), ``n_v + n_e`` (P2) and ``n_v + n_e + n_c`` (Q2), with ``n_v`` vertices, ``n_e``
    edges (facets) and ``n_c`` cells. On a structured ``N_x x N_y`` box this is ``(p N_x + 1)(p N_y + 1)``.
    """

    cell_dofs: Int[Array, "n_cells n_loc"]
    dof_coordinates: Float[Array, "n_dofs 2"]
    boundary_dofs: Int[Array, " n_bnd"]
    _facet_cell: Int[Array, " n_bf"]
    _facet_local: Int[Array, " n_bf"]
    n_dofs: int = eqx.field(static=True)

    def __init__(self, mesh: SimplexMesh | QuadMesh, element: LagrangeElement) -> None:
        if mesh.ndim != 2:
            raise ValueError(f"DofMap supports ndim = 2 meshes only, got ndim = {mesh.ndim}")  # PHASE2: 3D elements
        want = "triangle" if isinstance(mesh, SimplexMesh) else "quadrilateral"
        if element.cell != want:
            raise ValueError(f"element cell {element.cell!r} does not match the {type(mesh).__name__} ({want!r})")
        nodes = _concrete("nodes", mesh.nodes)
        cells = _concrete("cells", mesh.cells)
        facets = _concrete("facets", mesh.facets)
        cell_facets = _concrete("cell_facets", mesh.cell_facets)
        facet_cells = _concrete("facet_cells", mesh.facet_cells)
        idx = cells.dtype
        n_v, n_e, n_c = nodes.shape[0], facets.shape[0], cells.shape[0]
        blocks, coords = [cells], [nodes]
        if element.degree == 2:
            edge = cell_facets[:, _TRI_EDGE_FACETS] if want == "triangle" else cell_facets
            blocks.append(n_v + edge)
            coords.append(0.5 * (nodes[facets[:, 0]] + nodes[facets[:, 1]]))
            if want == "quadrilateral":
                blocks.append((n_v + n_e + np.arange(n_c, dtype=idx))[:, None])
                coords.append(np.mean(nodes[cells], axis=1, dtype=nodes.dtype))
        bf = np.flatnonzero(facet_cells[:, 1] < 0)
        owner = facet_cells[bf, 0]
        local = np.argmax(cell_facets[owner] == bf[:, None], axis=1)
        bnd = [facets[bf].reshape(-1)] + ([n_v + bf] if element.degree == 2 else [])
        self.cell_dofs = jnp.asarray(np.concatenate(blocks, axis=1).astype(idx))
        self.dof_coordinates = jnp.asarray(np.concatenate(coords, axis=0).astype(nodes.dtype))
        self.boundary_dofs = jnp.asarray(np.unique(np.concatenate(bnd)).astype(idx))
        self._facet_cell = jnp.asarray(owner.astype(idx))
        self._facet_local = jnp.asarray(local.astype(idx))
        self.n_dofs = int(sum(c.shape[0] for c in coords))

    def boundary_facets(self) -> tuple[Int[Array, " n_bf"], Int[Array, " n_bf"]]:
        """Return the (cell, local facet) pair of every boundary facet, in facet-id order.

        Returns
        -------
        tuple of Array of shape ``(n_bf,)``
            Owning cell and its local facet index (simplex: the facet opposite local vertex ``k``;
            quadrilateral: the edge ``(k, k + 1)``).
        """
        return self._facet_cell, self._facet_local
