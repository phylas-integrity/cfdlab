"""Uniform periodic 1D DG mesh: K elements on ``[lower, upper)`` with the GLL nodes of a ``ReferenceInterval``.

Discretization
    ``h = (upper - lower) / K``; element ``k`` covers ``[x_k, x_k + h]`` with ``x_k = lower + k h`` and nodes
    ``x_k + (h/2)(r_i + 1)``, stored element-major (``nodes[k (p + 1) + i]``); ``cells[k] = k (p + 1) + (0..p)``.
    The right neighbour of element ``K - 1`` is element 0 (periodic); the node at ``x = upper`` is the right end
    of the last element and is identified with ``lower`` by the operators (``cfdlab.dg.operators``).
Design order
    Not applicable (geometry only; the affine element map is exact).
AD modes
    None claimed: the mesh is static configuration (bounds and counts are static fields; nodes are constants).
Invariants
    ``sum measure("dof") = upper - lower`` (the dof measure is ``(h/2) M`` row sums, the integrals of the nodal
    basis); ``measure("cell") = h``; ``nodes[cells]`` equals ``coordinates("dof")``.
Limitations
    Uniform elements and periodic topology only; non-uniform or bounded meshes are not built (``# PHASE2:``).

References
----------
- J. S. Hesthaven, T. Warburton, Nodal Discontinuous Galerkin Methods: Algorithms, Analysis, and Applications,
  Springer, 2008, ch. 3, doi:10.1007/978-0-387-72067-8.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from cfdlab.core.interfaces import AbstractMesh, Location
from cfdlab.dg.reference1d import ReferenceInterval

__all__ = ["DGMesh1D"]


def _location_error(location: str) -> ValueError:
    return ValueError(f"DGMesh1D supports location 'dof', 'node' or 'cell', got {location!r}")


class DGMesh1D(AbstractMesh):
    """Final. ``K`` uniform periodic DG elements of order ``p`` on ``[lower, upper)``.

    Parameters
    ----------
    elements : int
        Number of elements ``K >= 2``.
    order : int
        Polynomial order ``p >= 1`` of the ``ReferenceInterval``.
    lower, upper : float
        Interval bounds, ``upper > lower`` (stored as float).

    Attributes
    ----------
    nodes : Array of shape ``(K (p + 1), 1)``
        All DG nodes, element-major.
    cells : Array of shape ``(K, p + 1)``
        Node indices of each element.
    reference : ReferenceInterval
        The reference element.

    Raises
    ------
    ValueError
        If ``elements < 2``, ``upper <= lower`` or ``order < 1``.

    Notes
    -----
    The constructor signature ``(elements, order, lower, upper)`` follows Phase 06 ``SEMMesh``.

    Examples
    --------
    >>> mesh = DGMesh1D(4, 1, 0.0, 1.0)
    >>> mesh.h(), mesh.nodes.shape
    (0.25, (8, 1))
    """

    nodes: Float[Array, "n_nodes 1"]
    cells: Int[Array, "n_cells n_vert"]
    ndim: int = eqx.field(static=True)
    elements: int = eqx.field(static=True)
    lower: float | int = eqx.field(static=True, converter=float)
    upper: float | int = eqx.field(static=True, converter=float)
    reference: ReferenceInterval

    def __init__(self, elements: int, order: int, lower: float | int, upper: float | int) -> None:
        elements, lo, hi = int(elements), float(lower), float(upper)
        if elements < 2:
            raise ValueError(f"elements={elements} must be at least 2")
        if not hi > lo:
            raise ValueError(f"upper={hi} must exceed lower={lo}")
        reference = ReferenceInterval(order)
        p = reference.order
        h = (hi - lo) / elements
        r = np.asarray(reference.r, dtype=np.float64)
        x = lo + h * np.arange(elements)[:, None] + 0.5 * h * (r[None, :] + 1.0)
        self.nodes = jnp.asarray(x.reshape(-1, 1))
        self.cells = jnp.asarray(np.arange(elements * (p + 1)).reshape(elements, p + 1))
        self.ndim = 1
        self.elements = elements
        self.lower = lo
        self.upper = hi
        self.reference = reference

    def h(self) -> float:
        """Return the element length ``(upper - lower) / K``."""
        return (self.upper - self.lower) / self.elements

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return node coordinates per element or the element centres.

        Parameters
        ----------
        location : Location
            ``"dof"`` or ``"node"`` (the DG nodes) or ``"cell"`` (element centres).

        Returns
        -------
        Array of shape ``(K, p + 1, 1)`` or ``(K, 1)``
            Coordinates.

        Raises
        ------
        ValueError
            For any other location.
        """
        if location in ("dof", "node"):
            return self.nodes[self.cells]
        if location == "cell":
            k = jnp.arange(self.elements, dtype=self.nodes.dtype)
            return (self.lower + self.h() * (k + 0.5))[:, None]
        raise _location_error(location)

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Return the nodal quadrature weights or the element lengths.

        Parameters
        ----------
        location : Location
            ``"dof"`` (or ``"node"``): ``(h/2)`` times the row sums of ``M``; ``"cell"``: ``h``.

        Returns
        -------
        Array of shape ``(K, p + 1)`` or ``(K,)``
            Positive measures; the dof entries sum to ``upper - lower``.

        Raises
        ------
        ValueError
            For any other location.
        """
        if location in ("dof", "node"):
            w = jnp.sum(self.reference.M, axis=1) * (0.5 * self.h())
            return jnp.broadcast_to(w, self.cells.shape)
        if location == "cell":
            return jnp.full((self.elements,), self.h(), dtype=self.nodes.dtype)
        raise _location_error(location)
