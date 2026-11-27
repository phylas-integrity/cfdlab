"""Simplex meshes (triangles in 2D, tetrahedra in 3D) with static connectivity.

Discretization: a mesh is a set of ``nodes`` and a table ``cells`` of ``ndim + 1`` node indices per
simplex, ordered so that the signed volume is positive. Facets (edges in 2D, triangles in 3D) are
derived once at construction, in NumPy outside ``jit``, together with the cell-facet and
facet-cell incidence tables. Cell geometry is exact for straight-sided simplices: volumes are
``det(E) / ndim!`` for the edge matrix ``E`` and outward area-weighted facet normals follow from
the adjugate of ``E`` (equivalently ``n_k = -ndim V grad(lambda_k)`` for barycentric ``lambda_k``).
The ``"node"`` measure is the lumped ``V / (ndim + 1)`` per incident cell.

Design order: not applicable (geometry only; values are exact up to round-off).

AD modes: connectivity arrays are integer leaves and are never differentiated. Node coordinates are
the only float leaves; volumes, normals and lumped weights are polynomial in them and support
``jvp`` and ``vjp``. Because the integer leaves rule out plain ``jax.jit``, ``jax.vmap`` and
``jax.grad`` on whole meshes or mesh fields, use ``eqx.filter_jit``, ``eqx.filter_vmap`` and
``eqx.filter_grad`` (replace ``nodes`` with ``eqx.tree_at`` to differentiate geometry).

Invariants: cell volumes sum to the domain volume; per-cell normals close (``sum_k n_k = 0``);
``sum_k n_k . x_k = ndim V`` for facet centroids ``x_k`` (Gauss theorem for ``u = x``); lumped node
weights sum to the domain volume; every facet is shared by one or two cells.

Limitations: connectivity is fixed at construction and building a mesh inside ``jit`` raises
``ValueError``; only straight-sided simplices (no curved elements); ``boundary_nodes`` and
``check_simplex_mesh`` need concrete arrays; ``ndim`` is 2 or 3. ``measure("cell")`` returns signed
volumes so that ``check_simplex_mesh`` can detect inverted cells (non-negative for valid meshes).

References
----------
- Freudenthal, H. (1942), Simplizialzerlegungen von beschrankter Flachheit, Ann. Math. 43,
  doi:10.2307/1968813.
- Kuhn, H. W. (1960), Some combinatorial lemmas in topology, IBM J. Res. Dev. 4,
  doi:10.1147/rd.45.0518.
"""

import itertools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from cfdlab.core.interfaces import AbstractMesh, Location

__all__ = ["SimplexMesh", "check_simplex_mesh", "structured_simplex_mesh"]


def _concrete(x: object) -> np.ndarray:
    """Return ``x`` as a NumPy array, or raise ``ValueError`` if it is a tracer."""
    try:
        return np.asarray(x)
    except jax.errors.TracerArrayConversionError as err:
        raise ValueError(
            "SimplexMesh connectivity is static: nodes and cells must be concrete arrays, not traced"
        ) from err


def _validate(nodes: Float[Array, "n_nodes ndim"], cells: Int[Array, "n_cells n_vert"]) -> None:
    """Check the static configuration rules shared by ``__init__`` and ``__check_init__``."""
    if nodes.ndim != 2 or cells.ndim != 2:
        raise ValueError(f"nodes and cells must be 2D arrays, got shapes {nodes.shape} and {cells.shape}")
    ndim = nodes.shape[1]
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got nodes of shape {nodes.shape}")
    if cells.shape[1] != ndim + 1:
        raise ValueError(f"cells must have ndim + 1 = {ndim + 1} vertices per cell, got shape {cells.shape}")
    if not jnp.issubdtype(cells.dtype, jnp.integer):
        raise ValueError(f"cells must have an integer dtype, got {cells.dtype}")
    if not jnp.issubdtype(nodes.dtype, jnp.floating):
        raise ValueError(f"nodes must have a floating dtype, got {nodes.dtype}")


def _location_error(location: str) -> ValueError:
    return ValueError(f"SimplexMesh supports locations 'node' and 'cell', got location {location!r}")


def _derive_facets(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(facets, cell_facets, facet_cells)`` from a concrete cell table (NumPy)."""
    n_cells, n_vert = cells.shape
    # Local facet k omits vertex k; sorted node tuples identify a facet independent of orientation.
    keys = np.empty((n_cells, n_vert, n_vert - 1), dtype=cells.dtype)
    for k in range(n_vert):
        keys[:, k, :] = np.sort(np.delete(cells, k, axis=1), axis=1)
    flat = keys.reshape(n_cells * n_vert, n_vert - 1)
    facets, inverse, counts = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    if counts.size and counts.max() > 2:
        raise ValueError("non-manifold mesh: a facet is shared by more than two cells")
    order = np.argsort(inverse, kind="stable")
    cell_of = order // n_vert
    starts = np.searchsorted(inverse[order], np.arange(facets.shape[0]))
    first = cell_of[starts]
    second = np.where(counts == 2, cell_of[np.minimum(starts + 1, cell_of.size - 1)], -1)
    facet_cells = np.stack([first, second], axis=1).astype(cells.dtype)
    cell_facets = inverse.reshape(n_cells, n_vert).astype(cells.dtype)
    return facets.astype(cells.dtype), cell_facets, facet_cells


class SimplexMesh(AbstractMesh):
    """Final. Simplex mesh with static connectivity.

    Parameters
    ----------
    nodes : Array of shape ``(n_nodes, ndim)``
        Node coordinates, ``ndim`` in (2, 3), floating dtype.
    cells : Array of shape ``(n_cells, ndim + 1)``
        Node indices per simplex, integer dtype, positively oriented for a valid mesh (see
        ``check_simplex_mesh``).

    Attributes
    ----------
    facets : Array of shape ``(n_facets, ndim)``
        Sorted node indices of each unique facet (derived).
    cell_facets : Array of shape ``(n_cells, ndim + 1)``
        Facet index opposite local vertex ``k`` (derived).
    facet_cells : Array of shape ``(n_facets, 2)``
        The one or two cells sharing a facet; ``-1`` in the second column marks a boundary facet.
    ndim : int
        Spatial dimension (static).

    Raises
    ------
    ValueError
        If ``ndim`` is not 2 or 3, ``cells.shape[1] != ndim + 1``, dtypes are wrong, the arrays are
        traced (construction inside ``jit``), or a facet is shared by more than two cells.

    Notes
    -----
    Volume ``V = det(E) / ndim!`` with edge rows ``e_j = x_j - x_0``. The outward area-weighted
    normal opposite vertex ``j >= 1`` is ``-adj(E)[:, j] / (ndim - 1)!`` and the one opposite
    vertex 0 is minus the sum of the others.

    Examples
    --------
    >>> m = structured_simplex_mesh((1, 1), (0.0, 0.0), (1.0, 1.0))
    >>> m.cells.shape
    (2, 3)
    """

    nodes: Float[Array, "n_nodes ndim"]
    cells: Int[Array, "n_cells n_vert"]
    facets: Int[Array, "n_facets ndim"]
    cell_facets: Int[Array, "n_cells n_vert"]
    facet_cells: Int[Array, "n_facets 2"]
    ndim: int = eqx.field(static=True)

    def __init__(self, nodes: Float[Array, "n_nodes ndim"], cells: Int[Array, "n_cells n_vert"]) -> None:
        _concrete(nodes)
        cells_np = _concrete(cells)
        nodes = jnp.asarray(nodes)
        cells = jnp.asarray(cells)
        _validate(nodes, cells)
        facets, cell_facets, facet_cells = _derive_facets(cells_np)
        self.nodes = nodes
        self.cells = cells
        self.facets = jnp.asarray(facets)
        self.cell_facets = jnp.asarray(cell_facets)
        self.facet_cells = jnp.asarray(facet_cells)
        self.ndim = int(nodes.shape[1])

    def __check_init__(self) -> None:
        """Validate ndim, vertex count and dtypes."""
        _validate(self.nodes, self.cells)

    def _edges(self) -> Float[Array, "n_cells ndim ndim"]:
        """Edge rows ``e_j = x_j - x_0`` for ``j = 1..ndim``."""
        x = jnp.asarray(self.nodes)[self.cells]
        return x[:, 1:, :] - x[:, :1, :]

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return node coordinates or cell centroids.

        Parameters
        ----------
        location : Location
            ``"node"`` or ``"cell"``.

        Returns
        -------
        Array of shape ``(n_nodes, ndim)`` or ``(n_cells, ndim)``
            Nodes, or the mean of the vertex coordinates of each cell.

        Raises
        ------
        ValueError
            If the location is not ``"node"`` or ``"cell"``.
        """
        if location == "node":
            return jnp.asarray(self.nodes)
        if location == "cell":
            return jnp.mean(jnp.asarray(self.nodes)[self.cells], axis=1)
        raise _location_error(location)

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Return cell volumes or lumped node weights.

        Parameters
        ----------
        location : Location
            ``"cell"`` or ``"node"``.

        Returns
        -------
        Array of shape ``(n_cells,)`` or ``(n_nodes,)``
            Signed simplex volumes (positive for a valid mesh), or ``V / (ndim + 1)`` summed over
            the cells incident to each node.

        Raises
        ------
        ValueError
            If the location is not ``"node"`` or ``"cell"``.
        """
        if location not in ("cell", "node"):
            raise _location_error(location)
        e = self._edges()
        if self.ndim == 2:
            vol = (e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]) / 2
        else:
            vol = jnp.sum(e[:, 0, :] * jnp.cross(e[:, 1, :], e[:, 2, :]), axis=-1) / 6
        if location == "cell":
            return vol
        share = jnp.repeat(vol / (self.ndim + 1), self.ndim + 1)
        return jnp.zeros(self.nodes.shape[0], dtype=vol.dtype).at[self.cells.reshape(-1)].add(share)

    def facet_normals(self) -> Float[Array, "n_cells n_vert ndim"]:
        """Return the outward area-weighted normal of each local facet.

        Returns
        -------
        Array of shape ``(n_cells, ndim + 1, ndim)``
            Entry ``[c, k]`` is the normal of the facet opposite local vertex ``k`` of cell ``c``;
            its length is the facet length (2D) or area (3D). The normals of a cell sum to zero.
        """
        e = self._edges()
        if self.ndim == 2:
            n1 = jnp.stack([-e[:, 1, 1], e[:, 1, 0]], axis=-1)
            n2 = jnp.stack([e[:, 0, 1], -e[:, 0, 0]], axis=-1)
            rest = jnp.stack([n1, n2], axis=1)
        else:
            n1 = -jnp.cross(e[:, 1, :], e[:, 2, :]) / 2
            n2 = -jnp.cross(e[:, 2, :], e[:, 0, :]) / 2
            n3 = -jnp.cross(e[:, 0, :], e[:, 1, :]) / 2
            rest = jnp.stack([n1, n2, n3], axis=1)
        n0 = -jnp.sum(rest, axis=1, keepdims=True)
        return jnp.concatenate([n0, rest], axis=1)

    def boundary_nodes(self) -> Int[Array, " n_bnd"]:
        """Return the sorted indices of nodes on boundary facets (concrete arrays only).

        Returns
        -------
        Array of shape ``(n_bnd,)``
            Unique node indices of facets that belong to exactly one cell.
        """
        boundary = np.asarray(self.facet_cells[:, 1]) < 0
        idx = np.unique(np.asarray(self.facets)[boundary])
        return jnp.asarray(idx, dtype=self.cells.dtype)


def check_simplex_mesh(mesh: SimplexMesh) -> None:
    """Validate a mesh outside ``jit``: index range and positive volumes.

    Parameters
    ----------
    mesh : SimplexMesh
        Mesh with concrete arrays.

    Raises
    ------
    ValueError
        If a cell index lies outside ``[0, n_nodes)``, or any cell has non-positive (inverted or
        degenerate) signed volume.
    """
    cells = np.asarray(mesh.cells)
    n_nodes = mesh.nodes.shape[0]
    if cells.size and (cells.min() < 0 or cells.max() >= n_nodes):
        raise ValueError(f"cell index out of range [0, {n_nodes}): min {cells.min()}, max {cells.max()}")
    vol = np.asarray(mesh.measure("cell"))
    bad = np.nonzero(~(vol > 0))[0]
    if bad.size:
        raise ValueError(f"non-positive cell volume in {bad.size} cell(s), first cell {int(bad[0])}: {vol[bad[0]]:.3e}")


def structured_simplex_mesh(
    shape: tuple[int, ...], lower: tuple[float | int, ...], upper: tuple[float | int, ...]
) -> SimplexMesh:
    """Triangulate a box: 2 triangles per square (2D) or 6 Kuhn tetrahedra per cube (3D).

    Parameters
    ----------
    shape : tuple of int
        Number of boxes per axis, ``len(shape)`` in (2, 3), every entry at least 1.
    lower, upper : tuple of float
        Box bounds per axis with ``upper_d > lower_d``.

    Returns
    -------
    SimplexMesh
        Conforming mesh with ``ndim! * prod(shape)`` positively oriented cells; node index is the
        C-order ravel of the ``(n_d + 1)`` node lattice.

    Raises
    ------
    ValueError
        If ``shape`` is not 2D or 3D with positive entries, the lengths of ``lower`` and ``upper``
        differ from ``len(shape)``, or ``upper <= lower`` on some axis.

    Notes
    -----
    Every box is split along the monotone lattice paths of the Freudenthal-Kuhn triangulation: for
    each permutation ``p`` of the axes the simplex has vertices ``v0, v0 + e_p0, v0 + e_p0 + e_p1, ...``.
    The same diagonals are used in every box, so the mesh is conforming. Odd permutations get their
    last two vertices swapped to make the orientation positive.
    """
    shape = tuple(int(n) for n in shape)
    nd = len(shape)
    if nd not in (2, 3) or any(n < 1 for n in shape):
        raise ValueError(f"shape must have 2 or 3 entries, each at least 1, got shape={shape}")
    if len(lower) != nd or len(upper) != nd:
        raise ValueError(f"lower={lower} and upper={upper} must have length {nd}")
    if not all(math.isfinite(float(x)) for x in (*lower, *upper)):
        raise ValueError(f"bounds must be finite, got lower={lower}, upper={upper}")
    if any(float(u) <= float(lo) for lo, u in zip(lower, upper, strict=True)):
        raise ValueError(f"upper must exceed lower on every axis, got lower={lower}, upper={upper}")

    axes = [np.linspace(float(lo), float(u), n + 1) for lo, u, n in zip(lower, upper, shape, strict=True)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, nd)
    lattice = np.arange(math.prod(n + 1 for n in shape)).reshape([n + 1 for n in shape])
    origins = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1).reshape(-1, nd)

    local: list[np.ndarray] = []
    for perm in itertools.permutations(range(nd)):
        steps = np.zeros((nd + 1, nd), dtype=np.int64)
        for j, axis in enumerate(perm):
            steps[j + 1 :] += np.eye(nd, dtype=np.int64)[axis]
        if np.linalg.det(steps[1:].astype(float)) < 0:
            steps[[nd - 1, nd]] = steps[[nd, nd - 1]]
        local.append(steps)
    cells = []
    for steps in local:
        pts = origins[:, None, :] + steps[None, :, :]  # (n_boxes, nd + 1, nd)
        cells.append(lattice[tuple(pts[..., d] for d in range(nd))])
    cell_arr = np.stack(cells, axis=1).reshape(-1, nd + 1)
    return SimplexMesh(jnp.asarray(nodes, dtype=jnp.result_type(float)), jnp.asarray(cell_arr))
