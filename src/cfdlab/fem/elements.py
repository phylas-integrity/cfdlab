"""Reference Lagrange elements: P1, P2 on the triangle and Q1, Q2 on the quadrilateral.

Discretization
    Triangle ``T = {(xi, eta): xi, eta >= 0, xi + eta <= 1}`` with barycentric coordinates
    ``lambda_0 = 1 - xi - eta``, ``lambda_1 = xi``, ``lambda_2 = eta``. P1: ``phi_i = lambda_i``. P2:
    vertex ``lambda_i (2 lambda_i - 1)``, edge ``(i, j)`` ``4 lambda_i lambda_j`` for the local edges
    ``(0, 1), (1, 2), (2, 0)``. Quadrilateral ``Q = [-1, 1]^2`` (vertices counterclockwise, VTK order):
    tensor products of the 1D Lagrange polynomials on ``{-1, 1}`` (Q1) and ``{-1, 0, 1}`` (Q2). Local
    dof order: vertices, then edge midpoints (Q2: edges ``(0,1), (1,2), (2,3), (3,0)``), then the
    Q2 centre.
Design order
    P_p and Q_p interpolation is exact on complete polynomials of degree ``p`` (P_p) or of degree
    ``p`` per variable (Q_p); interpolation error ``O(h^{p+1})`` in L2 on shape-regular meshes.
AD modes
    Bases, gradients and Hessians are closed-form ``jnp`` polynomials in the reference point (``jvp``,
    reverse mode, ``vmap``), in the dtype of the input points.
Invariants
    Partition of unity ``sum_a phi_a = 1`` (so ``sum_a grad phi_a = 0``), the Kronecker property
    ``phi_a(x_b) = delta_ab`` exactly at the reference nodes.
Limitations
    Degrees 1 and 2 only; 2D only (``# PHASE2:`` tetrahedra and hexahedra). The geometry map is
    handled by ``cfdlab.fem.space`` (P2/Q2 subparametric, straight edges).

References
----------
- T. J. R. Hughes, The Finite Element Method: Linear Static and Dynamic Finite Element Analysis, Dover,
  2000, ch. 3 (ISBN 978-0-486-41181-1, no DOI).
- S. C. Brenner, L. R. Scott, The Mathematical Theory of Finite Element Methods, 3rd ed., Springer,
  2008, doi:10.1007/978-0-387-75934-0.
"""

from typing import Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

__all__ = ["LagrangeElement"]

_TRI_NODES = {
    1: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    2: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]],
}
_TRI_EDGES = ((0, 1), (1, 2), (2, 0))
_QUAD_IDX = {
    1: [[-1, -1], [1, -1], [1, 1], [-1, 1]],
    2: [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0], [0, 0]],
}
_DLAMBDA = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])  # d lambda_i / d (xi, eta)


def _lagrange_1d(degree: int, x: Float[Array, " q"]) -> tuple[Float[Array, "q 3"], ...]:
    """Values, first and second derivatives of the 1D Lagrange factors, columns indexed by node + 1."""
    zero = jnp.zeros_like(x)
    if degree == 1:
        v = jnp.stack([0.5 * (1.0 - x), zero, 0.5 * (1.0 + x)], axis=-1)
        d = jnp.stack([zero - 0.5, zero, zero + 0.5], axis=-1)
        return v, d, jnp.zeros_like(v)
    v = jnp.stack([0.5 * x * (x - 1.0), 1.0 - x * x, 0.5 * x * (x + 1.0)], axis=-1)
    d = jnp.stack([x - 0.5, -2.0 * x, x + 0.5], axis=-1)
    d2 = jnp.stack([zero + 1.0, zero - 2.0, zero + 1.0], axis=-1)
    return v, d, d2


class LagrangeElement(eqx.Module):
    """Final, plain. Reference Lagrange element of degree 1 or 2 on a triangle or quadrilateral.

    Parameters
    ----------
    cell : {"triangle", "quadrilateral"}
        Reference cell (static).
    degree : int
        Polynomial degree, 1 or 2 (static).

    Raises
    ------
    ValueError
        If ``degree`` is not 1 or 2.

    Notes
    -----
    P2 on the triangle: ``phi_i = lambda_i (2 lambda_i - 1)``, ``phi_{ij} = 4 lambda_i lambda_j``.
    Q_p: ``phi_a(x, y) = l_{i(a)}(x) l_{j(a)}(y)`` with the 1D factors ``(1 -+ x)/2`` (p = 1) and
    ``x (x - 1)/2, 1 - x^2, x (x + 1)/2`` (p = 2).

    Examples
    --------
    >>> el = LagrangeElement("triangle", 1)
    >>> [float(v) for v in el.basis(jnp.asarray([[0.25, 0.5]]))[0]]
    [0.25, 0.25, 0.5]
    """

    cell: Literal["triangle", "quadrilateral"] = eqx.field(static=True)
    degree: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the degree."""
        if self.degree not in (1, 2):
            raise ValueError(f"degree={self.degree} must be 1 or 2")

    def n_local(self) -> int:
        """Return the number of local dofs: 3, 6 (P1, P2) or 4, 9 (Q1, Q2)."""
        if self.cell == "triangle":
            return len(_TRI_NODES[self.degree])
        return len(_QUAD_IDX[self.degree])

    def nodes(self) -> Float[Array, "n_loc 2"]:
        """Return the reference nodes in the local dof order (default float dtype)."""
        if self.cell == "triangle":
            return jnp.asarray(np.array(_TRI_NODES[self.degree]))
        return jnp.asarray(np.array(_QUAD_IDX[self.degree], dtype=np.float64))

    def _lambda(self, xi: Float[Array, "q 2"]) -> tuple[Float[Array, "q 3"], Float[Array, "3 2"]]:
        lam = jnp.stack([1.0 - xi[:, 0] - xi[:, 1], xi[:, 0], xi[:, 1]], axis=-1)
        return lam, jnp.asarray(_DLAMBDA, dtype=xi.dtype)

    def _factors(self, xi: Float[Array, "q 2"]) -> tuple[tuple[Float[Array, "q n_loc"], ...], ...]:
        """1D factors per local dof in x and in y: (value, first, second derivative) each."""
        idx = np.array(_QUAD_IDX[self.degree]) + 1
        fx = tuple(t[:, idx[:, 0]] for t in _lagrange_1d(self.degree, xi[:, 0]))
        fy = tuple(t[:, idx[:, 1]] for t in _lagrange_1d(self.degree, xi[:, 1]))
        return fx, fy

    def basis(self, xi: Float[Array, "q 2"]) -> Float[Array, "q n_loc"]:
        """Evaluate the basis at reference points.

        Parameters
        ----------
        xi : Array of shape ``(q, 2)``
            Reference points.

        Returns
        -------
        Array of shape ``(q, n_loc)``
            ``phi_a(xi_q)`` in the dtype of ``xi``.
        """
        if self.cell == "triangle":
            lam, _ = self._lambda(xi)
            if self.degree == 1:
                return lam
            edges = [4.0 * lam[:, i] * lam[:, j] for i, j in _TRI_EDGES]
            return jnp.concatenate([lam * (2.0 * lam - 1.0), jnp.stack(edges, axis=-1)], axis=-1)
        (vx, _, _), (vy, _, _) = self._factors(xi)
        return vx * vy

    def grad_basis(self, xi: Float[Array, "q 2"]) -> Float[Array, "q n_loc 2"]:
        """Evaluate reference gradients ``d phi_a / d (xi, eta)``.

        Parameters
        ----------
        xi : Array of shape ``(q, 2)``
            Reference points.

        Returns
        -------
        Array of shape ``(q, n_loc, 2)``
            In the dtype of ``xi``.

        Notes
        -----
        P2: ``grad phi_i = (4 lambda_i - 1) grad lambda_i``,
        ``grad phi_{ij} = 4 (lambda_j grad lambda_i + lambda_i grad lambda_j)``.
        """
        if self.cell == "triangle":
            lam, dl = self._lambda(xi)
            if self.degree == 1:
                return jnp.broadcast_to(dl, (xi.shape[0], 3, 2))
            vert = (4.0 * lam - 1.0)[:, :, None] * dl[None, :, :]
            edges = [4.0 * (lam[:, j, None] * dl[i] + lam[:, i, None] * dl[j]) for i, j in _TRI_EDGES]
            return jnp.concatenate([vert, jnp.stack(edges, axis=1)], axis=1)
        (vx, dx, _), (vy, dy, _) = self._factors(xi)
        return jnp.stack([dx * vy, vx * dy], axis=-1)

    def hessian_basis(self, xi: Float[Array, "q 2"]) -> Float[Array, "q n_loc 2 2"]:
        """Evaluate reference Hessians ``d^2 phi_a / d xi_k d xi_l`` (used by SUPG with P2).

        Parameters
        ----------
        xi : Array of shape ``(q, 2)``
            Reference points.

        Returns
        -------
        Array of shape ``(q, n_loc, 2, 2)``
            Symmetric in the last two axes, in the dtype of ``xi``; zero for P1.

        Notes
        -----
        P2: ``H phi_i = 4 grad lambda_i grad lambda_i^T``,
        ``H phi_{ij} = 4 (grad lambda_i grad lambda_j^T + grad lambda_j grad lambda_i^T)``.
        """
        q = xi.shape[0]
        if self.cell == "triangle":
            _, dl = self._lambda(xi)
            if self.degree == 1:
                return jnp.zeros((q, 3, 2, 2), dtype=xi.dtype)
            vert = [4.0 * jnp.outer(dl[i], dl[i]) for i in range(3)]
            edges = [4.0 * (jnp.outer(dl[i], dl[j]) + jnp.outer(dl[j], dl[i])) for i, j in _TRI_EDGES]
            h = jnp.stack(vert + edges, axis=0)
            return jnp.broadcast_to(h, (q, 6, 2, 2))
        (vx, dx, d2x), (vy, dy, d2y) = self._factors(xi)
        xy = dx * dy
        row0 = jnp.stack([d2x * vy, xy], axis=-1)
        row1 = jnp.stack([xy, vx * d2y], axis=-1)
        return jnp.stack([row0, row1], axis=-2)
