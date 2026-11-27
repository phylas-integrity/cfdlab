"""Gauss-Lobatto-Legendre (GLL) rule: Legendre recurrence, nodes, weights and differentiation matrix.

Discretization
    ``p + 1`` GLL points on ``[-1, 1]``: the ends ``+-1`` and the ``p - 1`` zeros of ``P_p'``. The
    interior zeros are found by Newton's method on ``g(x) = x P_p(x) - P_{p-1}(x)`` (proportional to
    ``(1 - x^2) P_p'(x)``), whose derivative is ``(p + 1) P_p(x)``, from the Chebyshev guess
    ``-cos(pi j / p)``, iterated per node until the update is exactly zero or, below 16 ulp of 1,
    stops shrinking (in float64 the iteration ends in a one-ulp cycle for ``p >= 3``, measured); the
    nodes are then
    symmetrized.
    Weights ``w_i = 2 / (p (p + 1) P_p(x_i)^2)``; differentiation matrix
    ``D_ij = P_p(x_i) / (P_p(x_j) (x_i - x_j))`` for ``i != j``, ``D_00 = -p (p + 1) / 4``,
    ``D_pp = p (p + 1) / 4``, other diagonal entries 0.
Design order
    Quadrature exact for polynomials of degree ``2p - 1``; ``D`` exact on polynomials of degree ``p``.
AD modes
    ``legendre`` is a ``jnp`` polynomial in ``x`` (``jvp``, reverse mode, ``vmap``). The nodes,
    weights and matrix are setup-time float64 NumPy constants (forward-only, not claimed).
Invariants
    Nodes exactly antisymmetric with exact ends, weights exactly symmetric and positive, weights sum
    to 2 at round-off, rows of ``D`` annihilate constants.
Limitations
    Newton runs in float64 NumPy; the cast to the JAX default float happens on return. Large ``p``
    (beyond a few hundred) is not tested.

References
----------
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
- M. O. Deville, P. F. Fischer, E. H. Mund, High-Order Methods for Incompressible Fluid Flow,
  Cambridge University Press, 2002, doi:10.1017/CBO9780511546792.
- G. H. Golub, J. H. Welsch, Math. Comp. 23, 221-230, 1969, doi:10.1090/S0025-5718-69-99647-1.
"""

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

__all__ = ["gll_differentiation_matrix", "gll_nodes_weights", "legendre"]

_MAX_NEWTON = 100
_ULP_LEVEL = 16 * float(np.finfo(np.float64).eps)  # 16 ulp of 1.0


def _check_p(p: int, minimum: int) -> int:
    p = int(p)
    if p < minimum:
        raise ValueError(f"p={p} must be >= {minimum}")
    return p


def legendre(p: int, x: Float[Array, " n"]) -> Float[Array, " n"]:
    """Evaluate the Legendre polynomial ``P_p`` by the three-term recurrence.

    Parameters
    ----------
    p : int
        Degree (static), ``p >= 0``.
    x : Array of shape ``(n,)``
        Evaluation points.

    Returns
    -------
    Array of shape ``(n,)``
        ``P_p(x)`` in the dtype of ``x``.

    Raises
    ------
    ValueError
        If ``p < 0``.

    Notes
    -----
    Bonnet's recurrence ``(k + 1) P_{k+1} = (2k + 1) x P_k - k P_{k-1}``, ``P_0 = 1``, ``P_1 = x``.

    Examples
    --------
    >>> [float(v) for v in legendre(2, jnp.asarray([0.0, 1.0]))]
    [-0.5, 1.0]
    """
    p = _check_p(p, 0)
    prev = jnp.ones_like(x)
    if p == 0:
        return prev
    cur = x
    for k in range(1, p):
        prev, cur = cur, ((2 * k + 1) * x * cur - k * prev) / (k + 1)
    return cur


def _legendre_pair_np(p: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(P_p(x), P_{p-1}(x))`` in float64 NumPy, ``p >= 1``."""
    prev = np.ones_like(x)
    cur = x.copy()
    for k in range(1, p):
        prev, cur = cur, ((2 * k + 1) * x * cur - k * prev) / (k + 1)
    return cur, prev


def _nodes_np(p: int) -> np.ndarray:
    x = -np.cos(np.pi * np.arange(p + 1) / p)
    x[0], x[-1] = -1.0, 1.0
    if p >= 2:
        xi = x[1:-1].copy()
        active = np.ones(xi.shape, dtype=bool)
        last = np.full(xi.shape, np.inf)
        for _ in range(_MAX_NEWTON):
            pp, pm = _legendre_pair_np(p, xi)
            dx = (xi * pp - pm) / ((p + 1) * pp)
            # a node stops once its update is exactly zero, or is at the ulp level of [-1, 1] and no
            # longer shrinks (the one-ulp cycle of float64 Newton)
            cycling = (np.abs(dx) >= last) & (np.abs(dx) <= _ULP_LEVEL)
            active &= (dx != 0.0) & ~cycling
            if not np.any(active):
                break
            xi = np.where(active, xi - dx, xi)
            last = np.abs(dx)
        x[1:-1] = xi
    return 0.5 * (x - x[::-1])


def gll_nodes_weights(p: int) -> tuple[Float[Array, " p1"], Float[Array, " p1"]]:
    """Return the ``p + 1`` GLL nodes (ascending) and weights on ``[-1, 1]``.

    Parameters
    ----------
    p : int
        Polynomial order (static), ``p >= 1``.

    Returns
    -------
    nodes : Array of shape ``(p + 1,)``
        Ascending nodes, ``nodes[0] = -1`` and ``nodes[-1] = 1`` exactly.
    weights : Array of shape ``(p + 1,)``
        Positive weights ``2 / (p (p + 1) P_p(x_i)^2)``, exactly symmetric.

    Raises
    ------
    ValueError
        If ``p < 1``.

    Notes
    -----
    Exact for polynomials of degree ``2p - 1`` (Canuto et al. 2006, section 2.2.3).

    Examples
    --------
    >>> x, w = gll_nodes_weights(2)
    >>> [round(float(v), 6) for v in w]
    [0.333333, 1.333333, 0.333333]
    """
    p = _check_p(p, 1)
    x = _nodes_np(p)
    pp, _ = _legendre_pair_np(p, x)
    w = 2.0 / (p * (p + 1) * pp**2)
    return jnp.asarray(x), jnp.asarray(0.5 * (w + w[::-1]))


def gll_differentiation_matrix(p: int) -> Float[Array, "p1 p1"]:
    """Return the GLL collocation derivative matrix on ``[-1, 1]``.

    Parameters
    ----------
    p : int
        Polynomial order (static), ``p >= 1``.

    Returns
    -------
    Array of shape ``(p + 1, p + 1)``
        ``D`` with ``(D u)_i = (I_p u)'(x_i)`` for the Lagrange interpolant ``I_p u`` at the nodes.

    Raises
    ------
    ValueError
        If ``p < 1``.

    Notes
    -----
    ``D_ij = P_p(x_i) / (P_p(x_j) (x_i - x_j))``, ``i != j``; ``D_00 = -p (p + 1) / 4``,
    ``D_pp = p (p + 1) / 4``, other diagonal entries 0 (Deville, Fischer and Mund 2002, section 2.4).
    """
    p = _check_p(p, 1)
    x = _nodes_np(p)
    pp, _ = _legendre_pair_np(p, x)
    i, j = np.meshgrid(np.arange(p + 1), np.arange(p + 1), indexing="ij")
    off = i != j
    d = np.zeros((p + 1, p + 1))
    diff = np.where(off, x[i] - x[j], 1.0)
    d[off] = (pp[i] / (pp[j] * diff))[off]
    d[0, 0] = -p * (p + 1) / 4.0
    d[p, p] = p * (p + 1) / 4.0
    return jnp.asarray(d)
