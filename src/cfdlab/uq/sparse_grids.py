"""Probabilists' Gauss-Hermite rules by Golub-Welsch and Smolyak sparse grids for ``N(0, I_d)`` expectations.

Discretization
    ``gauss_hermite(m)`` is the ``m``-point Gauss rule for the standard normal density: nodes are the
    eigenvalues of the symmetric tridiagonal Jacobi matrix of the monic probabilists' Hermite recurrence
    ``He_{k+1} = x He_k - k He_{k-1}`` (zero diagonal, off-diagonal ``sqrt(k)``, ``k = 1..m-1``), weights
    the squared first components of the normalized eigenvectors (Golub and Welsch 1969; ``mu_0 = 1``).
    ``smolyak_gauss_hermite(d, ell)`` is the Smolyak combination of tensor products of these rules with
    ``m(i) = i`` points per level, level ``q = d + ell`` (Gerstner and Griebel 1998; Barthelmann, Novak
    and Ritter 2000); coincident nodes are merged with summed weights.
Design order
    ``gauss_hermite(m)`` is exact for polynomials of degree ``2m - 1``. ``smolyak_gauss_hermite(d, ell)``
    is exact for every polynomial of total degree ``2 ell + 1`` (Novak-Ritter exactness of Smolyak rules
    built from Gauss rules); total degree ``2 ell + 2`` is not integrated exactly.
AD modes
    None: rules are setup-time float64 NumPy constants (``numpy.linalg.eigh``, forward-only) cast with
    ``jnp.asarray`` to the default float. A ``QuadratureRule`` is a PyTree and can be passed to ``jit``.
Invariants
    Weights sum to 1 (the rules integrate constants exactly); Gauss-Hermite weights are positive and its
    nodes ascend and are symmetric about 0; Smolyak points are distinct and sorted lexicographically.
Limitations
    Smolyak weights can be negative, so ``sum |w|`` (which bounds the amplification of integrand errors) exceeds
    1 and is reported by the tests; the merge tolerance is 14 decimals; the point count grows like
    ``O(d^ell)``, intended for moderate ``d`` and ``ell``. Only the non-nested ``m(i) = i`` growth is offered.

References
----------
- G. H. Golub, J. H. Welsch, Calculation of Gauss quadrature rules, Math. Comp. 23, 221-230, 1969,
  doi:10.1090/S0025-5718-69-99647-1.
- T. Gerstner, M. Griebel, Numerical integration using sparse grids, Numer. Algorithms 18, 209-232, 1998,
  doi:10.1023/A:1019129717644.
- V. Barthelmann, E. Novak, K. Ritter, High dimensional polynomial interpolation on sparse grids, Adv.
  Comput. Math. 12, 273-288, 2000, doi:10.1023/A:1018977404843.
"""

import itertools
import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float
from numpy.typing import NDArray

__all__ = ["QuadratureRule", "gauss_hermite", "smolyak_gauss_hermite"]

_MERGE_DECIMALS = 14


class QuadratureRule(eqx.Module):
    """Final, plain. A quadrature rule for expectations under ``N(0, I_d)``.

    Parameters
    ----------
    points : Array of shape ``(q, d)``
        Quadrature nodes.
    weights : Array of shape ``(q,)``
        Quadrature weights, ``E f(xi) ~ sum_k w_k f(x_k)``; they sum to 1 and may be negative (Smolyak).

    Examples
    --------
    >>> r = gauss_hermite(2)
    >>> r.points.shape, [float(w) for w in r.weights]
    ((2, 1), [0.5, 0.5])
    """

    points: Float[Array, "q d"]
    weights: Float[Array, " q"]


def _gauss_hermite_np(m: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Golub-Welsch in float64 NumPy: ascending nodes and weights, symmetrized about 0."""
    off = np.sqrt(np.arange(1, m, dtype=np.float64))
    jac = np.diag(off, 1) + np.diag(off, -1)
    nodes, vecs = np.linalg.eigh(jac)
    weights = vecs[0, :] ** 2
    # The rule is symmetric in exact arithmetic; symmetrizing makes the centre node exactly 0 for odd m.
    nodes = 0.5 * (nodes - nodes[::-1])
    weights = 0.5 * (weights + weights[::-1])
    return nodes, weights / np.sum(weights)


def gauss_hermite(m: int) -> QuadratureRule:
    """Return the ``m``-point probabilists' Gauss-Hermite rule for ``N(0, 1)`` (points of shape ``(m, 1)``).

    Parameters
    ----------
    m : int
        Number of points, ``m >= 1``.

    Returns
    -------
    QuadratureRule
        Ascending nodes, positive weights summing to 1, exact to degree ``2m - 1``, in the default float.

    Raises
    ------
    ValueError
        If ``m < 1``.

    Notes
    -----
    Jacobi matrix ``J_{k,k+1} = J_{k+1,k} = sqrt(k)``, ``k = 1..m-1``, zero diagonal; ``J = V diag(x) V^T``
    gives nodes ``x_j`` and weights ``w_j = mu_0 V_{0j}^2`` with ``mu_0 = E 1 = 1``. The error for
    ``x^{2m}`` is ``E He_m^2 = m!`` (the rule annihilates the square of the monic ``He_m``). Nodes and
    weights are symmetrized, ``x <- (x - reverse(x)) / 2``, ``w <- (w + reverse(w)) / 2``, then ``w`` is
    divided by ``sum w`` (round-off changes only).

    Examples
    --------
    >>> [round(float(w), 6) for w in gauss_hermite(3).weights]
    [0.166667, 0.666667, 0.166667]
    """
    m = int(m)
    if m < 1:
        raise ValueError(f"m={m} must be >= 1")
    x, w = _gauss_hermite_np(m)
    return QuadratureRule(points=jnp.asarray(x[:, None]), weights=jnp.asarray(w))


def smolyak_gauss_hermite(d: int, ell: int) -> QuadratureRule:
    """Return the Smolyak sparse-grid rule of level ``ell`` for ``N(0, I_d)`` built from Gauss-Hermite rules.

    Parameters
    ----------
    d : int
        Dimension, ``d >= 1``.
    ell : int
        Sparse-grid level, ``ell >= 0`` (``ell = 0`` is the single point at the origin).

    Returns
    -------
    QuadratureRule
        Distinct points of shape ``(q, d)`` sorted lexicographically and weights of shape ``(q,)`` summing
        to 1, exact for every polynomial of total degree ``2 ell + 1``, in the default float.

    Raises
    ------
    ValueError
        If ``d < 1`` or ``ell < 0``.

    Notes
    -----
    With ``q = d + ell``, ``|i| = i_1 + ... + i_d`` and ``Q_i`` the ``i``-point rule of :func:`gauss_hermite`,

    ``Q = sum_{q - d + 1 <= |i| <= q, i_j >= 1} (-1)^(q - |i|) binom(d - 1, q - |i|) (Q_{i_1} x ... x Q_{i_d})``

    (the combination technique of Wasilkowski and Wozniakowski in the form of Gerstner and Griebel 1998).
    Tensor nodes that agree to 14 decimals are merged and their weights summed. For ``d = 1`` the sum has the
    single term ``i = ell + 1``. For ``d = 3``: 1, 7 and 25 points with ``sum |w| = 1, 5, 13`` at
    ``ell = 0, 1, 2``.

    Examples
    --------
    >>> r = smolyak_gauss_hermite(3, 1)
    >>> r.points.shape, round(float(r.weights.sum()), 12)
    ((7, 3), 1.0)
    """
    d, ell = int(d), int(ell)
    if d < 1:
        raise ValueError(f"d={d} must be >= 1")
    if ell < 0:
        raise ValueError(f"ell={ell} must be >= 0")
    q = d + ell
    rules = {i: _gauss_hermite_np(i) for i in range(1, ell + 2)}
    merged: dict[tuple[float, ...], tuple[NDArray[np.float64], float]] = {}
    for idx in itertools.product(range(1, ell + 2), repeat=d):
        gap = q - sum(idx)
        if gap < 0 or gap > d - 1:
            continue
        coef = (-1.0) ** gap * math.comb(d - 1, gap)
        for combo in itertools.product(*(range(i) for i in idx)):
            point = np.asarray([rules[i][0][k] for i, k in zip(idx, combo, strict=True)], dtype=np.float64)
            weight = coef * math.prod(float(rules[i][1][k]) for i, k in zip(idx, combo, strict=True))
            key = tuple(float(v) for v in np.round(point, _MERGE_DECIMALS) + 0.0)
            if key in merged:
                merged[key] = (merged[key][0], merged[key][1] + weight)
            else:
                merged[key] = (point, weight)
    keys = sorted(merged)
    pts = np.stack([merged[k][0] for k in keys])
    wts = np.asarray([merged[k][1] for k in keys], dtype=np.float64)
    return QuadratureRule(points=jnp.asarray(pts), weights=jnp.asarray(wts))
