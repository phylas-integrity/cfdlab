"""Hermite polynomial chaos on total-degree multi-index sets, coefficients by sparse-grid projection.

Discretization
    ``xi ~ N(0, I_d)``; basis ``Psi_a(xi) = prod_j psi_{a_j}(xi_j)`` with the orthonormal probabilists'
    Hermite polynomials ``psi_n = He_n / sqrt(n!)`` (the Gaussian member of the Wiener-Askey scheme, Xiu and
    Karniadakis 2002), over the total-degree set ``{a : |a| <= p}`` (``binom(d + p, p)`` members) in graded
    order. The model ``f(xi) ~ sum_a c_a Psi_a(xi)`` has coefficients by discrete projection on a quadrature
    rule ``(x_k, w_k)``, ``c_a = sum_k w_k Psi_a(x_k) f(x_k)``, usually a Smolyak rule from
    :mod:`cfdlab.uq.sparse_grids`.
Design order
    Spectral in ``p`` for analytic ``f``. The projection is exact when every product ``f Psi_a`` lies in the
    rule's exactness: for a model polynomial of degree ``r`` and ``smolyak_gauss_hermite(d, ell)`` (exact to
    total degree ``2 ell + 1``), the condition is ``2 ell + 1 >= r + p``; mean and covariance are then exact
    at round-off.
AD modes
    ``jvp`` and reverse through :func:`fit_pce` (linear in the ``f`` values) and through
    :class:`PolynomialChaos` evaluation (polynomial in ``xi``, linear in the coefficients); not claimed
    separately in the AD-mode registry.
Invariants
    ``mean() = c_0`` and ``covariance() = sum_{a != 0} c_a c_a^T`` (orthonormality); the zero index comes
    first; the covariance is symmetric positive semidefinite by construction.
Limitations
    Only Gaussian inputs (Hermite) and total-degree sets; the basis size grows like ``binom(d + p, p)``;
    aliasing (inexact projection) is silent when ``2 ell + 1 < r + p`` or ``f`` is not polynomial.

References
----------
- D. Xiu, G. E. Karniadakis, The Wiener-Askey polynomial chaos for stochastic differential equations, SIAM J.
  Sci. Comput. 24, 619-644, 2002, doi:10.1137/S1064827501387826.
"""

import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.uq.sparse_grids import QuadratureRule

__all__ = ["PolynomialChaos", "fit_pce", "hermite_basis", "total_degree_indices"]


def _compositions(total: int, d: int) -> list[tuple[int, ...]]:
    """All ``a`` in ``N^d`` with ``|a| = total``, descending lexicographic."""
    if d == 1:
        return [(total,)]
    return [(first, *rest) for first in range(total, -1, -1) for rest in _compositions(total - first, d - 1)]


def total_degree_indices(d: int, p: int) -> tuple[tuple[int, ...], ...]:
    """Return the total-degree multi-index set ``{a in N^d : |a| <= p}`` in graded order.

    Parameters
    ----------
    d : int
        Stochastic dimension, ``d >= 1``.
    p : int
        Total degree, ``p >= 0``.

    Returns
    -------
    tuple of tuple of int
        ``binom(d + p, p)`` multi-indices sorted by total degree, descending lexicographic within a degree;
        the zero index ``(0, ..., 0)`` first.

    Raises
    ------
    ValueError
        If ``d < 1`` or ``p < 0``.

    Notes
    -----
    Graded order: ``|a| < |b|`` puts ``a`` first; for ``|a| = |b|`` the lexicographically larger index comes
    first, so the first variable's powers lead (``(1, 0)`` before ``(0, 1)``).

    Examples
    --------
    >>> total_degree_indices(2, 2)
    ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
    """
    d, p = int(d), int(p)
    if d < 1:
        raise ValueError(f"d={d} must be >= 1")
    if p < 0:
        raise ValueError(f"p={p} must be >= 0")
    return tuple(a for total in range(p + 1) for a in _compositions(total, d))


def hermite_basis(xi: Float[Array, "q d"], indices: tuple[tuple[int, ...], ...]) -> Float[Array, "q b"]:
    """Evaluate the orthonormal tensor Hermite basis ``Psi_a(xi)`` at ``q`` points for each index ``a``.

    Parameters
    ----------
    xi : Array of shape ``(q, d)``
        Evaluation points (standard normal coordinates).
    indices : tuple of tuple of int
        Multi-indices of length ``d`` (static Python data).

    Returns
    -------
    Array of shape ``(q, b)``
        ``Psi_a(xi_k)`` with ``b = len(indices)``, in the dtype of ``xi``.

    Raises
    ------
    ValueError
        If an index length differs from the point dimension ``d``.

    Notes
    -----
    ``psi_0 = 1``, ``psi_1 = x``, ``psi_{n+1} = (x psi_n - sqrt(n) psi_{n-1}) / sqrt(n + 1)``, the normalized
    form of ``He_{n+1} = x He_n - n He_{n-1}`` with ``psi_n = He_n / sqrt(n!)``, so ``E psi_m psi_n =
    delta_mn`` under ``N(0, 1)``; ``Psi_a(xi) = prod_j psi_{a_j}(xi_j)``.

    Examples
    --------
    >>> [round(float(v), 6) for v in hermite_basis(jnp.asarray([[2.0]]), ((0,), (1,), (2,)))[0]]
    [1.0, 2.0, 2.12132]
    """
    d = xi.shape[1]
    if any(len(a) != d for a in indices):
        raise ValueError(f"index dimension differs from the point dimension d={d}")
    n_max = max((max(a) for a in indices), default=0)
    per_dim: list[list[Array]] = []
    for j in range(d):
        x = xi[:, j]
        psi = [jnp.ones_like(x)]
        if n_max >= 1:
            psi.append(x)
        for n in range(1, n_max):
            psi.append((x * psi[n] - math.sqrt(n) * psi[n - 1]) / math.sqrt(n + 1))
        per_dim.append(psi)
    cols = []
    for a in indices:
        col = jnp.ones_like(xi[:, 0])
        for j, n in enumerate(a):
            if n > 0:
                col = col * per_dim[j][n]
        cols.append(col)
    return jnp.stack(cols, axis=1)


class PolynomialChaos(eqx.Module):
    """Final, plain. A vector-valued Hermite chaos expansion ``f(xi) ~ sum_a c_a Psi_a(xi)``, ``xi ~ N(0, I_d)``.

    Parameters
    ----------
    indices : tuple of tuple of int
        Static multi-indices in graded order with ``(0, ..., 0)`` first (as from :func:`total_degree_indices`).
    coefficients : Array of shape ``(b, m)``
        Row ``k`` holds ``c_a`` for ``a = indices[k]``.

    Notes
    -----
    By orthonormality ``E f = c_0`` and ``Cov f = sum_{a != 0} c_a c_a^T``.

    Examples
    --------
    >>> pc = PolynomialChaos(indices=((0,), (1,)), coefficients=jnp.asarray([[1.0], [2.0]]))
    >>> float(pc.mean()[0]), float(pc.covariance()[0, 0])
    (1.0, 4.0)
    """

    indices: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    coefficients: Float[Array, "b m"]

    def __call__(self, xi: Float[Array, "q d"]) -> Float[Array, "q m"]:
        """Evaluate the expansion at ``q`` points: ``hermite_basis(xi, indices) @ coefficients``.

        Parameters
        ----------
        xi : Array of shape ``(q, d)``
            Standard normal coordinates.

        Returns
        -------
        Array of shape ``(q, m)``
            ``sum_a c_a Psi_a(xi_k)``.

        Raises
        ------
        ValueError
            If ``d`` differs from the index dimension.
        """
        return hermite_basis(xi, self.indices) @ self.coefficients

    def mean(self) -> Float[Array, " m"]:
        """Return ``E f = c_0`` (the coefficient of the zero index).

        Returns
        -------
        Array of shape ``(m,)``
            The mean of the expansion under ``N(0, I_d)``.
        """
        return self.coefficients[0]

    def covariance(self) -> Float[Array, "m m"]:
        """Return ``Cov f = sum_{a != 0} c_a c_a^T`` (zero for ``p = 0``).

        Returns
        -------
        Array of shape ``(m, m)``
            The covariance of the expansion under ``N(0, I_d)``.
        """
        c = self.coefficients[1:]
        return c.T @ c


def fit_pce(f: Callable[[Float[Array, " d"]], Float[Array, " m"]], rule: QuadratureRule, p: int) -> PolynomialChaos:
    """Fit a total-degree Hermite chaos of degree ``p`` to ``f`` by discrete projection on ``rule``.

    Parameters
    ----------
    f : callable
        Model ``xi -> y`` from shape ``(d,)`` to shape ``(m,)``; traceable by ``jax.vmap``.
    rule : QuadratureRule
        Rule for ``N(0, I_d)`` (for example ``smolyak_gauss_hermite(d, ell)``); ``d`` is its point dimension.
    p : int
        Total degree, ``p >= 0``.

    Returns
    -------
    PolynomialChaos
        Indices ``total_degree_indices(d, p)`` and coefficients of shape ``(binom(d + p, p), m)``.

    Raises
    ------
    ValueError
        If ``p < 0``.

    Notes
    -----
    ``c_a = sum_k w_k Psi_a(x_k) f(x_k)``, with ``f`` evaluated by ``jax.vmap`` at the rule points. Exactness
    rule: for ``f`` a polynomial of total degree ``r`` and a rule exact to total degree ``2 ell + 1``
    (``smolyak_gauss_hermite(d, ell)``), the projection, mean and covariance are exact when
    ``2 ell + 1 >= r + p``. Otherwise the uncaptured products alias silently (for ``y = xi^T Q xi``,
    ``p = 2``, ``ell = 1`` gives variance 8.75 instead of ``2 tr Q^2 = 11.86``).

    Examples
    --------
    >>> from cfdlab.uq.sparse_grids import gauss_hermite
    >>> pc = fit_pce(lambda x: x**2, gauss_hermite(3), 2)
    >>> round(float(pc.mean()[0]), 12), round(float(pc.covariance()[0, 0]), 12)
    (1.0, 2.0)
    """
    p = int(p)
    if p < 0:
        raise ValueError(f"p={p} must be >= 0")
    indices = total_degree_indices(rule.points.shape[1], p)
    values = jax.vmap(f)(rule.points)
    psi = hermite_basis(rule.points, indices)
    return PolynomialChaos(indices=indices, coefficients=psi.T @ (rule.weights[:, None] * values))
