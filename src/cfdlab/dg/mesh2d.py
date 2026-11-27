"""Periodic 2D DG triangle mesh: the Phase 01 Freudenthal triangulation of a box with warp-and-blend nodes.

Discretization
    Cells are those of ``cfdlab.meshes.simplex.structured_simplex_mesh(shape, lower, upper)`` (two positively
    oriented triangles per box). Vertices ``x0, x1, x2`` of cell ``k`` map the reference triangle affinely,
    ``x = -(r + s)/2 x0 + (1 + r)/2 x1 + (1 + s)/2 x2``, so per cell ``x_r = (x1 - x0)/2``, ``x_s = (x2 - x0)/2``,
    ``J = x_r y_s - x_s y_r``, ``r_x = y_s / J``, ``s_x = -y_r / J``, ``r_y = -x_s / J``, ``s_y = x_r / J``.
    Face ``f`` is the edge from vertex ``f`` to ``f + 1``; its outward normal times ``sJ`` is ``(y_r, -x_r)``,
    ``(y_s - y_r, x_r - x_s)``, ``(-y_s, x_s)``, with ``sJ`` the face length over 2 and ``Fscale = sJ / J``
    (Hesthaven and Warburton 2008, section 6.1). DG nodes are stored element-major; ``neighbor_nodes[k, f, i]`` is
    the flat index of the node of the neighbouring cell at the same position modulo the period.
Design order
    Not applicable (geometry; the affine map is exact).
AD modes
    None claimed: connectivity and periodic matching are setup-time NumPy (float64) constants.
Invariants
    ``J > 0`` equals the cell area / 2; unit outward normals with ``sum_f sJ_f n_f = 0`` per cell; ``measure("dof")``
    (``J`` times the row sums of ``M``) sums to the box area; ``neighbor_nodes`` is an involution between cells.
Limitations
    Periodic boxes only; affine (straight-sided) triangles; exterior nodes are matched once in NumPy by coordinates
    modulo the period with tolerance ``1e-9`` of the box size.

References
----------
- J. S. Hesthaven, T. Warburton, Nodal Discontinuous Galerkin Methods: Algorithms, Analysis, and Applications,
  Springer, 2008, ch. 6, doi:10.1007/978-0-387-72067-8.
"""

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from cfdlab.core.interfaces import AbstractMesh, Location
from cfdlab.dg.reference2d import ReferenceTriangle
from cfdlab.meshes.simplex import structured_simplex_mesh

__all__ = ["DGTriangleMesh"]

_MATCH_TOL = 1e-9  # relative to the box size


def _floats(t: tuple[float | int, ...]) -> tuple[float, ...]:
    return tuple(float(v) for v in t)


def _location_error(location: str) -> ValueError:
    return ValueError(f"DGTriangleMesh supports location 'dof', 'node' or 'cell', got {location!r}")


def _metrics(v: np.ndarray) -> dict[str, np.ndarray]:
    """Per-cell metric terms and per-face normals, ``sJ`` and ``Fscale`` of affine triangles ``v`` (K, 3, 2)."""
    xr, yr = 0.5 * (v[:, 1, 0] - v[:, 0, 0]), 0.5 * (v[:, 1, 1] - v[:, 0, 1])
    xs, ys = 0.5 * (v[:, 2, 0] - v[:, 0, 0]), 0.5 * (v[:, 2, 1] - v[:, 0, 1])
    jac = xr * ys - xs * yr
    nx = np.stack([yr, ys - yr, -ys], axis=1)
    ny = np.stack([-xr, xr - xs, xs], axis=1)
    sj = np.hypot(nx, ny)
    return {
        "rx": ys / jac,
        "sx": -yr / jac,
        "ry": -xs / jac,
        "sy": xr / jac,
        "J": jac,
        "nx": nx / sj,
        "ny": ny / sj,
        "sJ": sj,
        "Fscale": sj / jac[:, None],
    }


def _neighbors(x: np.ndarray, faces: np.ndarray, lower: np.ndarray, period: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Flat index of the exterior partner of every face node (periodic), matched by coordinates modulo the period."""
    k, n_p, _ = x.shape
    fx = x[:, faces]  # (K, 3, nfp, 2)
    mid = 0.5 * (fx[:, :, 0] + fx[:, :, -1])  # face midpoints lie on the h/2 lattice
    key = np.mod(np.rint((mid - lower) / (0.5 * h)).astype(np.int64), np.rint(2 * period / h).astype(np.int64))
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for c in range(k):
        for f in range(3):
            groups.setdefault((int(key[c, f, 0]), int(key[c, f, 1])), []).append((c, f))
    out = np.full((k, 3, faces.shape[1]), -1, dtype=np.int64)
    tol = _MATCH_TOL * float(np.max(period))
    for members in groups.values():
        if len(members) != 2 or members[0][0] == members[1][0]:
            raise ValueError(f"periodic face matching failed: faces {members} share a midpoint")
        for (c, f), (c2, f2) in (members, members[::-1]):
            # translate the partner face by the period vector that maps its midpoint onto this one, then match
            # positions (unambiguous even when both ends of a face coincide modulo the period, shape entry 1)
            shift = period * np.rint((mid[c, f] - mid[c2, f2]) / period)
            d = fx[c, f][:, None, :] - (fx[c2, f2] + shift)[None, :, :]
            hit = np.all(np.abs(d) <= tol, axis=-1)
            if not np.all(hit.sum(axis=1) == 1):
                raise ValueError(f"periodic node matching failed between faces {(c, f)} and {(c2, f2)}")
            out[c, f] = c2 * n_p + faces[f2][np.argmax(hit, axis=1)]
    return out


class DGTriangleMesh(AbstractMesh):
    """Final. Periodic DG mesh of order ``p`` on the Freudenthal triangulation of ``[lower, upper)``.

    Parameters
    ----------
    shape : tuple of int
        Boxes per axis ``(n_x, n_y)``, entries ``>= 1`` (``2 n_x n_y`` triangles).
    order : int
        Polynomial order of the ``ReferenceTriangle``, ``1 <= p <= 8``.
    lower, upper : tuple of float
        Box corners, ``upper > lower`` on both axes (stored as float).

    Attributes
    ----------
    nodes : Array of shape ``(K np, 2)``
        All DG nodes, element-major.
    cells : Array of shape ``(K, np)``
        Node indices of each element.
    reference : ReferenceTriangle
        The reference element.
    geometric : dict of str to Array
        ``rx, sx, ry, sy, J`` of shape ``(K,)``; ``nx, ny, sJ, Fscale`` of shape ``(K, 3)``.
    neighbor_nodes : Array of shape ``(K, 3, nfp)``
        Flat index of the matching exterior node of every face node (periodic).

    Raises
    ------
    ValueError
        If ``shape`` does not have two entries ``>= 1``, ``upper <= lower`` on an axis, or the order is invalid.

    Notes
    -----
    The constructor signature ``(shape, order, lower, upper)`` follows Phase 06 ``SEMMesh``.

    Examples
    --------
    >>> mesh = DGTriangleMesh((2, 2), 1, (0.0, 0.0), (1.0, 1.0))
    >>> mesh.cells.shape, mesh.neighbor_nodes.shape
    ((8, 3), (8, 3, 2))
    """

    nodes: Float[Array, "n_nodes 2"]
    cells: Int[Array, "n_cells np"]
    ndim: int = eqx.field(static=True)
    shape: tuple[int, int] = eqx.field(static=True)
    lower: tuple[float | int, float | int] = eqx.field(static=True, converter=_floats)
    upper: tuple[float | int, float | int] = eqx.field(static=True, converter=_floats)
    reference: ReferenceTriangle
    geometric: dict[str, Any]
    neighbor_nodes: Int[Array, "n_cells 3 nfp"]

    def __init__(
        self,
        shape: tuple[int, int],
        order: int,
        lower: tuple[float | int, float | int],
        upper: tuple[float | int, float | int],
    ) -> None:
        shp = tuple(int(n) for n in shape)
        if len(shp) != 2 or any(n < 1 for n in shp):
            raise ValueError(f"shape={shape} must have two entries, each at least 1")
        lo, hi = _floats(lower), _floats(upper)
        if len(lo) != 2 or len(hi) != 2 or any(b <= a for a, b in zip(lo, hi, strict=True)):
            raise ValueError(f"upper={hi} must exceed lower={lo} on both axes")
        reference = ReferenceTriangle(order)
        base = structured_simplex_mesh(shp, lo, hi)
        v = np.asarray(base.nodes, dtype=np.float64)[np.asarray(base.cells)]  # (K, 3, 2)
        r, s = np.asarray(reference.r, dtype=np.float64), np.asarray(reference.s, dtype=np.float64)
        shape_fns = np.stack([-(r + s) / 2, (1 + r) / 2, (1 + s) / 2], axis=1)  # (np, 3)
        x = np.einsum("nv,kvd->knd", shape_fns, v)
        k, n_p = x.shape[0], r.size
        period = np.asarray(hi) - np.asarray(lo)
        h = period / np.asarray(shp)
        faces = np.asarray(reference.face_nodes)
        self.nodes = jnp.asarray(x.reshape(-1, 2))
        self.cells = jnp.asarray(np.arange(k * n_p).reshape(k, n_p))
        self.ndim = 2
        self.shape = (shp[0], shp[1])
        self.lower = lo
        self.upper = hi
        self.reference = reference
        self.geometric = {name: jnp.asarray(a) for name, a in _metrics(v).items()}
        self.neighbor_nodes = jnp.asarray(_neighbors(x, faces, np.asarray(lo), period, h))

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return node coordinates per element or the cell centroids.

        Parameters
        ----------
        location : Location
            ``"dof"`` or ``"node"`` (the DG nodes) or ``"cell"`` (centroids).

        Returns
        -------
        Array of shape ``(K, np, 2)`` or ``(K, 2)``
            Coordinates.

        Raises
        ------
        ValueError
            For any other location.
        """
        if location in ("dof", "node"):
            return self.nodes[self.cells]
        if location == "cell":
            x = self.nodes[self.cells]
            v = x[:, self.reference.face_nodes[:, 0]]  # the three vertices (first node of each face)
            return jnp.mean(v, axis=1)
        raise _location_error(location)

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Return the nodal mass weights or the cell areas.

        Parameters
        ----------
        location : Location
            ``"dof"`` (or ``"node"``): ``J`` times the row sums of ``M``; ``"cell"``: ``2 J`` (the area).

        Returns
        -------
        Array of shape ``(K, np)`` or ``(K,)``
            Measures; the dof entries sum to the box area.

        Raises
        ------
        ValueError
            For any other location.
        """
        jac = self.geometric["J"]
        if location in ("dof", "node"):
            return jac[:, None] * jnp.sum(self.reference.M, axis=1)[None, :]
        if location == "cell":
            return 2.0 * jac
        raise _location_error(location)
