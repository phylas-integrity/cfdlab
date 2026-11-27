"""Nodal DG reference interval on Gauss-Lobatto-Legendre nodes: Vandermonde, differentiation and mass matrices.

Discretization
    On ``[-1, 1]`` with the ``p + 1`` GLL nodes ``r_i`` of ``cfdlab.sem.gll``: the orthonormal Legendre basis
    ``Ptilde_j = sqrt((2j + 1)/2) P_j``, the Vandermonde matrix ``V_ij = Ptilde_j(r_i)``, its derivative
    ``Vr_ij = Ptilde_j'(r_i)``, the nodal differentiation matrix ``Dr = Vr V^{-1}``, the exact mass matrix
    ``M = (V V^T)^{-1}`` of the Lagrange basis ``l_i`` and its inverse ``V V^T``; ``mean_weights`` are the row sums
    of ``M`` over 2, so that ``mean_weights . u`` is the element mean (Hesthaven and Warburton 2008, ch. 3).
    ``P_j`` and ``P_j'`` come from the three-term recurrence ``(j + 1) P_{j+1} = (2j + 1) r P_j - j P_{j-1}`` and
    ``P_{j+1}' = P_{j-1}' + (2j + 1) P_j``.
Design order
    ``Dr`` is exact on polynomials of degree ``p``; ``M`` integrates products of degree-``p`` interpolants exactly.
AD modes
    None claimed: the matrices are setup-time float64 NumPy constants cast with ``jnp.asarray`` to the default float.
Invariants
    ``M Dr + (M Dr)^T = diag(-1, 0, ..., 0, 1)`` (summation by parts); ``mean_weights`` sum to 1 and equal the GLL
    weights over 2 (``int l_i`` has degree ``p <= 2p - 1``); ``M`` is symmetric positive definite.
Limitations
    ``cond(V)`` grows slowly with ``p`` (orthonormal basis on GLL nodes); orders up to a few tens are intended.

References
----------
- J. S. Hesthaven, T. Warburton, Nodal Discontinuous Galerkin Methods: Algorithms, Analysis, and Applications,
  Springer, 2008, ch. 3, doi:10.1007/978-0-387-72067-8.
- A. T. Patera, A spectral element method for fluid dynamics: laminar flow in a channel expansion, J. Comput.
  Phys. 54, 468-488, 1984, doi:10.1016/0021-9991(84)90128-1 (the GLL nodes reused from Phase 06).
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from cfdlab.sem.gll import gll_nodes_weights

__all__ = ["ReferenceInterval"]


def _orthonormal_legendre(p: int, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``V_ij = Ptilde_j(r_i)`` and ``Vr_ij = Ptilde_j'(r_i)`` for ``j = 0..p`` (float64 NumPy)."""
    val = np.zeros((r.size, p + 1))
    der = np.zeros((r.size, p + 1))
    val[:, 0] = 1.0
    if p >= 1:
        val[:, 1] = r
        der[:, 1] = 1.0
    for j in range(1, p):
        val[:, j + 1] = ((2 * j + 1) * r * val[:, j] - j * val[:, j - 1]) / (j + 1)
        der[:, j + 1] = der[:, j - 1] + (2 * j + 1) * val[:, j]
    scale = np.sqrt((2 * np.arange(p + 1) + 1) / 2.0)
    return val * scale, der * scale


class ReferenceInterval(eqx.Module):
    """Final, plain. Nodal DG reference element of order ``p`` on the GLL nodes of ``[-1, 1]``.

    Parameters
    ----------
    order : int
        Polynomial order ``p >= 1`` (static).

    Attributes
    ----------
    r : Array of shape ``(p + 1,)``
        GLL nodes, ``cfdlab.sem.gll.gll_nodes_weights(p)[0]``.
    V : Array of shape ``(p + 1, p + 1)``
        Orthonormal Legendre Vandermonde ``V_ij = sqrt((2j + 1)/2) P_j(r_i)``.
    Dr : Array of shape ``(p + 1, p + 1)``
        ``Vr V^{-1}``.
    M, Minv : Array of shape ``(p + 1, p + 1)``
        ``(V V^T)^{-1}`` and ``V V^T``.
    mean_weights : Array of shape ``(p + 1,)``
        Row sums of ``M`` over 2 (sum to 1).

    Raises
    ------
    ValueError
        If ``order < 1``.

    Notes
    -----
    With the orthonormal basis, ``u(r) = sum_j uhat_j Ptilde_j(r)``, ``u = V uhat`` at the nodes and
    ``int l_i l_j = sum_k (V^{-1})_{ki} (V^{-1})_{kj}``, i.e. ``M = V^{-T} V^{-1}``.

    Examples
    --------
    >>> ref = ReferenceInterval(2)
    >>> [round(float(w), 6) for w in ref.mean_weights]
    [0.166667, 0.666667, 0.166667]
    """

    order: int = eqx.field(static=True)
    r: Float[Array, " np1"]
    V: Float[Array, "np1 np1"]
    Dr: Float[Array, "np1 np1"]
    M: Float[Array, "np1 np1"]
    Minv: Float[Array, "np1 np1"]
    mean_weights: Float[Array, " np1"]

    def __init__(self, order: int) -> None:
        order = int(order)
        if order < 1:
            raise ValueError(f"order={order} must be at least 1")
        r = gll_nodes_weights(order)[0]
        rn = np.asarray(r, dtype=np.float64)
        v, vr = _orthonormal_legendre(order, rn)
        vinv = np.linalg.inv(v)
        minv = v @ v.T
        m = vinv.T @ vinv
        m = 0.5 * (m + m.T)  # exactly symmetric
        minv = 0.5 * (minv + minv.T)
        self.order = order
        self.r = r
        self.V = jnp.asarray(v)
        self.Dr = jnp.asarray(vr @ vinv)
        self.M = jnp.asarray(m)
        self.Minv = jnp.asarray(minv)
        self.mean_weights = jnp.asarray(m.sum(axis=1) / 2.0)
