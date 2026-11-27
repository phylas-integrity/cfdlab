"""Quadrilateral (2D) and hexahedral (3D) meshes with static connectivity.

Discretization: conforming meshes of bilinear quadrilaterals (``n_vert = 4``, counterclockwise)
or trilinear hexahedra (``n_vert = 8``, VTK vertex order: bottom face ``0 1 2 3`` counterclockwise
seen from above, top face ``4 5 6 7`` above it). The geometric map of a cell is the multilinear
interpolation of its vertices over the reference cube ``[-1, 1]^d``. Cell volumes are the
Gauss-Legendre integral of the Jacobian determinant with ``2^d`` points (2 per direction), which
is exact for these maps: ``det J`` has degree at most 1 per variable in 2D and at most 2 in 3D,
and 2-point Gauss integrates degree 3. Facet normals of hexahedra are the integral of
``x_xi cross x_eta`` over each bilinear face with the same rule (exact, degree 1 per variable); in
2D the edges are straight and the normal is the rotated edge vector.

Design order: not applicable (geometry only; values are exact up to round-off).

AD modes: ``nodes`` is a floating leaf and ``measure``, ``coordinates`` and ``facet_normals`` are
smooth compositions of ``jnp`` primitives, so ``jax.grad``, ``jax.jvp`` and ``jax.vjp`` with
respect to the node positions work (use ``eqx.tree_at`` to substitute ``nodes``). Connectivity
arrays are integer leaves: transforms over a mesh or a ``Field`` on it use ``eqx.filter_jit``,
``eqx.filter_vmap`` and ``eqx.filter_grad``.

Invariants: cell volumes of a positively oriented mesh are positive and tile the domain; the
area-weighted outward normals of each cell sum to zero (closed surface); the two cells sharing a
facet see opposite normals; lumped node weights sum to the total volume.

Limitations: connectivity is built with NumPy at construction from concrete arrays (building a
mesh inside ``jit`` raises ``ValueError``); conforming meshes only (a facet belongs to at most two
cells); ``check_quad_mesh`` and ``boundary_nodes`` run outside ``jit``; ``cell`` coordinates are
the vertex mean (the image of the reference center), not the volume centroid; a bowtie cell with
positive total volume but a negative Jacobian at some Gauss point is not detected.

References
----------
- Hughes, T. J. R. (2000). The Finite Element Method: Linear Static and Dynamic Finite Element
  Analysis. Dover. ISBN 978-0-486-41181-1 (isoparametric maps and Gauss quadrature, chapter 3).
- Schroeder, W., Martin, K., Lorensen, B. (2006). The Visualization Toolkit, 4th ed., Kitware
  (VTK vertex and face ordering of the linear hexahedron).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from cfdlab.core.interfaces import AbstractMesh, Location

__all__ = ["QuadMesh", "check_quad_mesh", "structured_quad_mesh"]

# Reference vertices of the unit cube in VTK hexahedron order; the first 4 (first 2 coordinates)
# are the counterclockwise quadrilateral.
_HEX_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.int64
)
# Local facets, each listed so that (p1 - p0) x (p3 - p0) (3D) or the rotated edge (2D) points outward.
_QUAD_FACETS = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int64)
_HEX_FACETS = np.array(
    [[0, 4, 7, 3], [1, 2, 6, 5], [0, 1, 5, 4], [3, 7, 6, 2], [0, 3, 2, 1], [4, 5, 6, 7]], dtype=np.int64
)


def _corners(ndim: int) -> np.ndarray:
    return _HEX_CORNERS[: 2**ndim, :ndim]


def _local_facets(ndim: int) -> np.ndarray:
    return _QUAD_FACETS if ndim == 2 else _HEX_FACETS


def _shape_grads(ndim: int) -> np.ndarray:
    """Gradients ``dN_i/dxi_k`` at the ``2^ndim`` Gauss points of ``[-1, 1]^ndim``, shape (q, 2^ndim, ndim)."""
    g = 1.0 / math.sqrt(3.0)
    pts = np.array(np.meshgrid(*([[-g, g]] * ndim), indexing="ij")).reshape(ndim, -1).T  # (q, ndim)
    s = 2.0 * _corners(ndim) - 1.0  # (nv, ndim), vertex signs
    f = (1.0 + s[None, :, :] * pts[:, None, :]) / 2.0  # (q, nv, ndim) factors N^(1d)
    grads = np.empty((pts.shape[0], s.shape[0], ndim))
    for k in range(ndim):
        other = np.delete(f, k, axis=2).prod(axis=2)
        grads[:, :, k] = s[None, :, k] / 2.0 * other
    return grads


def _det(j: Float[Array, "*b d d"]) -> Float[Array, "*b"]:
    """Return the determinant of 2x2 or 3x3 matrices by cofactor expansion."""
    if j.shape[-1] == 2:
        return j[..., 0, 0] * j[..., 1, 1] - j[..., 0, 1] * j[..., 1, 0]
    return (
        j[..., 0, 0] * (j[..., 1, 1] * j[..., 2, 2] - j[..., 1, 2] * j[..., 2, 1])
        - j[..., 0, 1] * (j[..., 1, 0] * j[..., 2, 2] - j[..., 1, 2] * j[..., 2, 0])
        + j[..., 0, 2] * (j[..., 1, 0] * j[..., 2, 1] - j[..., 1, 1] * j[..., 2, 0])
    )


def _cell_volumes(x: Float[Array, "n_cells n_vert ndim"]) -> Float[Array, " n_cells"]:
    """Gauss quadrature (unit weights on ``[-1, 1]^d``) of the Jacobian determinant of each cell."""
    ndim = x.shape[-1]
    dn = jnp.asarray(_shape_grads(ndim), dtype=x.dtype)  # (q, nv, ndim)
    jac = jnp.einsum("cia,qik->cqak", x, dn)
    return jnp.sum(_det(jac), axis=1)


def _validate(nodes: Float[Array, "n_nodes ndim"], cells: Int[Array, "n_cells n_vert"]) -> None:
    """Check static rules shared by ``__init__`` and ``__check_init__`` (shapes and dtypes only)."""
    if nodes.ndim != 2 or cells.ndim != 2:
        raise ValueError(f"nodes and cells must be 2D arrays, got shapes {nodes.shape} and {cells.shape}")
    ndim = int(nodes.shape[1])
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got nodes.shape={tuple(nodes.shape)}")
    if cells.shape[1] != 2**ndim:
        raise ValueError(f"n_vert must be 2**ndim = {2**ndim}, got cells.shape={tuple(cells.shape)}")
    if not jnp.issubdtype(cells.dtype, jnp.integer):
        raise ValueError(f"cells must have an integer dtype, got {cells.dtype}")
    if not jnp.issubdtype(nodes.dtype, jnp.floating):
        raise ValueError(f"nodes must have a floating dtype, got {nodes.dtype}")


def _derive_facets(cells: np.ndarray, ndim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Global facets, per-cell facet ids and facet-to-cell table from concrete connectivity (NumPy)."""
    lf = _local_facets(ndim)
    n_cells, n_lf = cells.shape[0], lf.shape[0]
    raw = cells[:, lf].reshape(n_cells * n_lf, lf.shape[1])  # entry e = c * n_lf + j
    keys = np.sort(raw, axis=1)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    n_facets = first.shape[0]
    counts = np.bincount(inverse, minlength=n_facets)
    if counts.size and counts.max() > 2:
        raise ValueError(f"mesh is not conforming: a facet is shared by more than two cells (max {int(counts.max())})")
    order = np.argsort(inverse, kind="stable")
    start = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    cell_of = order // n_lf
    facet_cells = np.full((n_facets, 2), -1, dtype=cells.dtype)
    facet_cells[:, 0] = cell_of[start]
    two = counts == 2
    facet_cells[two, 1] = cell_of[start[two] + 1]
    return raw[first], inverse.reshape(n_cells, n_lf).astype(cells.dtype), facet_cells


class QuadMesh(AbstractMesh):
    """Final. Conforming quadrilateral (2D) or hexahedral (3D) mesh with static connectivity.

    Parameters
    ----------
    nodes : Array of shape ``(n_nodes, ndim)``
        Vertex coordinates, floating dtype, ``ndim`` in (2, 3).
    cells : Array of shape ``(n_cells, n_vert)``
        Vertex indices per cell, ``n_vert = 2**ndim``; counterclockwise quadrilaterals or
        VTK-ordered hexahedra. Must be concrete (not traced).

    Attributes
    ----------
    facets : Array of shape ``(n_facets, 2 ** (ndim - 1))``
        Node ids of each unique facet (edges in 2D, quadrilateral faces in 3D), in the local
        orientation of the first cell that owns it.
    cell_facets : Array of shape ``(n_cells, 2 * ndim)``
        Global facet id of each local facet. Local facets in 2D are the edges ``(0,1), (1,2),
        (2,3), (3,0)``; in 3D the faces ``(0,4,7,3)`` (x low), ``(1,2,6,5)`` (x high),
        ``(0,1,5,4)`` (y low), ``(3,7,6,2)`` (y high), ``(0,3,2,1)`` (z low), ``(4,5,6,7)`` (z high).
    facet_cells : Array of shape ``(n_facets, 2)``
        Owning cells in ascending order; ``-1`` marks a boundary facet.
    ndim : int
        Spatial dimension (static).

    Raises
    ------
    ValueError
        If ``ndim`` is not 2 or 3, ``n_vert != 2**ndim``, dtypes are wrong, a node index is out
        of range, a facet is shared by more than two cells, or ``cells`` is traced.

    Notes
    -----
    Cell map ``x(xi) = sum_i N_i(xi) x_i`` with ``N_i = prod_k (1 + s_ik xi_k) / 2`` and vertex
    signs ``s_ik = +-1``. Volume ``V = sum_q det J(xi_q)`` over the ``2^d`` Gauss points.
    """

    nodes: Float[Array, "n_nodes ndim"]
    cells: Int[Array, "n_cells n_vert"]
    facets: Int[Array, "n_facets nfv"]
    cell_facets: Int[Array, "n_cells nlf"]
    facet_cells: Int[Array, "n_facets 2"]
    ndim: int = eqx.field(static=True)

    def __init__(self, nodes: Float[Array, "n_nodes ndim"], cells: Int[Array, "n_cells n_vert"]) -> None:
        nodes = jnp.asarray(nodes)
        cells = jnp.asarray(cells)
        _validate(nodes, cells)
        ndim = int(nodes.shape[1])
        try:
            c = np.asarray(cells)
        except jax.errors.TracerArrayConversionError as err:
            raise ValueError("QuadMesh connectivity is static: cells must be concrete, not traced (no jit)") from err
        if c.size and (c.min() < 0 or c.max() >= nodes.shape[0]):
            raise ValueError(f"node index out of range [0, {nodes.shape[0]}): min {c.min()}, max {c.max()}")
        facets, cell_facets, facet_cells = _derive_facets(c, ndim)
        self.nodes = nodes
        self.cells = cells
        self.facets = jnp.asarray(facets, dtype=cells.dtype)
        self.cell_facets = jnp.asarray(cell_facets, dtype=cells.dtype)
        self.facet_cells = jnp.asarray(facet_cells, dtype=cells.dtype)
        self.ndim = ndim

    def __check_init__(self) -> None:
        """Validate shapes and dtypes."""
        _validate(self.nodes, self.cells)
        if self.ndim != self.nodes.shape[1]:
            raise ValueError(f"ndim={self.ndim} does not match nodes.shape={tuple(self.nodes.shape)}")

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return node coordinates or cell centers.

        Parameters
        ----------
        location : Location
            ``"node"`` or ``"cell"``.

        Returns
        -------
        Array of shape ``(*pts, ndim)``
            ``nodes`` for ``"node"``; vertex means (the image of the reference center) for ``"cell"``.

        Raises
        ------
        ValueError
            For any other location.
        """
        if location == "node":
            return self.nodes
        if location == "cell":
            return jnp.mean(self.nodes[self.cells], axis=1)
        raise ValueError(f"QuadMesh supports locations 'node' and 'cell', got {location!r}")

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Return cell volumes or lumped node weights.

        Parameters
        ----------
        location : Location
            ``"cell"`` or ``"node"``.

        Returns
        -------
        Array of shape ``(*pts,)``
            Gauss-quadrature volumes for ``"cell"``; for ``"node"`` each cell contributes
            ``V / 2**ndim`` to each of its vertices.

        Raises
        ------
        ValueError
            For any other location.
        """
        if location not in ("cell", "node"):
            raise ValueError(f"QuadMesh supports locations 'node' and 'cell', got {location!r}")
        vol = _cell_volumes(self.nodes[self.cells])
        if location == "cell":
            return vol
        nv = self.cells.shape[1]
        return jax.ops.segment_sum(jnp.repeat(vol / nv, nv), self.cells.reshape(-1), num_segments=self.nodes.shape[0])

    def facet_normals(self) -> Float[Array, "n_cells nlf ndim"]:
        """Return the outward area-weighted normal of each local facet.

        Returns
        -------
        Array of shape ``(n_cells, 2 * ndim, ndim)``
            ``integral over the facet of n dA``. In 2D the rotated edge vector ``(t_y, -t_x)``;
            in 3D the Gauss integral of ``x_xi cross x_eta`` over the bilinear face.
        """
        ndim = self.ndim
        lf = _local_facets(ndim)
        x = self.nodes[self.cells][:, lf, :]  # (nc, nlf, nfv, ndim)
        if ndim == 2:
            t = x[:, :, 1, :] - x[:, :, 0, :]
            return jnp.stack([t[..., 1], -t[..., 0]], axis=-1)
        dm = jnp.asarray(_shape_grads(2), dtype=x.dtype)  # (4, 4, 2)
        tan = jnp.einsum("cfia,qik->cfqak", x, dm)
        n = jnp.cross(tan[..., 0], tan[..., 1])
        return jnp.sum(n, axis=2)

    def boundary_nodes(self) -> Int[Array, " n_bnd"]:
        """Return the sorted ids of nodes on boundary facets (outside ``jit``).

        Returns
        -------
        Array of shape ``(n_bnd,)``
            Unique node ids of facets owned by a single cell.
        """
        fc = np.asarray(self.facet_cells)
        ids = np.unique(np.asarray(self.facets)[fc[:, 1] < 0])
        return jnp.asarray(ids, dtype=self.cells.dtype)


def check_quad_mesh(mesh: QuadMesh) -> None:
    """Validate a mesh outside ``jit``: node indices in range and all cell volumes positive.

    Parameters
    ----------
    mesh : QuadMesh
        Mesh to check (concrete arrays).

    Raises
    ------
    ValueError
        If a node index is outside ``[0, n_nodes)`` or a cell has non-positive volume (inverted
        or degenerate cell); the message names the offending cell.
    """
    cells = np.asarray(mesh.cells)
    n_nodes = int(mesh.nodes.shape[0])
    if cells.size and (cells.min() < 0 or cells.max() >= n_nodes):
        raise ValueError(f"node index out of range [0, {n_nodes}): min {cells.min()}, max {cells.max()}")
    vol = np.asarray(mesh.measure("cell"))
    bad = np.nonzero(~(vol > 0.0))[0]
    if bad.size:
        raise ValueError(f"cell {int(bad[0])} has non-positive volume {vol[bad[0]]:.6g} ({bad.size} bad cells)")


def structured_quad_mesh(
    shape: tuple[int, ...], lower: tuple[float | int, ...], upper: tuple[float | int, ...]
) -> QuadMesh:
    """Build a structured quadrilateral or hexahedral mesh of a box.

    Parameters
    ----------
    shape : tuple of int
        Cells per axis; ``len(shape)`` is 2 or 3, entries at least 1.
    lower, upper : tuple of float
        Box corners, finite, ``upper > lower`` on every axis.

    Returns
    -------
    QuadMesh
        ``prod(shape)`` cells, cell index ``ravel(i, j[, k])`` in C order, node index
        ``ravel`` over ``shape + 1`` in C order; positively oriented.

    Raises
    ------
    ValueError
        If ``len(shape)`` is not 2 or 3, lengths differ, an axis is empty, bounds are not finite
        or ``upper <= lower``.
    """
    ndim = len(shape)
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got shape={tuple(shape)}")
    if len(lower) != ndim or len(upper) != ndim:
        raise ValueError(f"lower={tuple(lower)} and upper={tuple(upper)} must have length {ndim}")
    if any(int(n) < 1 for n in shape):
        raise ValueError(f"every cell count must be >= 1, got shape={tuple(shape)}")
    lo = tuple(float(v) for v in lower)
    up = tuple(float(v) for v in upper)
    if not all(math.isfinite(v) for v in (*lo, *up)):
        raise ValueError(f"bounds must be finite, got lower={lo}, upper={up}")
    if any(u <= lw for lw, u in zip(lo, up, strict=True)):
        raise ValueError(f"upper must exceed lower on every axis, got lower={lo}, upper={up}")
    shp = tuple(int(n) for n in shape)
    axes = [np.linspace(lw, u, n + 1) for lw, u, n in zip(lo, up, shp, strict=True)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, ndim)
    node_ids = np.arange(nodes.shape[0]).reshape(tuple(n + 1 for n in shp))
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in shp], indexing="ij"), axis=-1).reshape(-1, ndim)
    corners = _corners(ndim)
    cells = np.stack([node_ids[tuple((idx + c).T)] for c in corners], axis=1)
    return QuadMesh(jnp.asarray(nodes, dtype=jnp.result_type(float)), jnp.asarray(cells))
