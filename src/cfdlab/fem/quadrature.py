"""Gauss quadrature rules: Gauss-Jacobi by Golub-Welsch, Gauss-Legendre, conical triangle and tensor quad rules.

Discretization
    ``gauss_jacobi(n, a, b)`` returns the ``n`` Gauss nodes and weights for the weight
    ``(1 - x)^a (1 + x)^b`` on ``[-1, 1]``: the nodes are the eigenvalues of the symmetric Jacobi
    (tridiagonal) matrix of the monic Jacobi recurrence and the weights are ``mu_0 v_{0j}^2`` for the
    normalized eigenvectors ``v_j`` (Golub and Welsch 1969). ``gauss_legendre(n)`` is ``a = b = 0``.
    The triangle rule is the conical (Stroud) product in Duffy collapsed coordinates,
    ``xi = u``, ``eta = v (1 - u)``, with ``u`` from ``gauss_jacobi(n, 1, 0)`` and ``v`` from
    ``gauss_legendre(n)``, both mapped to ``[0, 1]``. The quadrilateral rule is the tensor product of
    ``gauss_legendre(n)`` on ``[-1, 1]^2``.
Design order
    ``n`` Gauss points are exact for polynomials of degree ``2n - 1`` (total degree on the triangle,
    per-variable degree on the quadrilateral); degree ``2n`` is not integrated exactly.
AD modes
    None: rules are setup-time float64 NumPy constants cast with ``jnp.asarray`` to the default float
    (forward-only, not differentiated). A ``QuadratureRule`` is a PyTree and can be passed to ``jit``.
Invariants
    Weights are positive; Gauss-Legendre weights sum to 2, triangle weights to 1/2 (the reference
    area), quadrilateral weights to 4; nodes ascend (1D) and lie inside the reference cell.
Limitations
    ``numpy.linalg.eigh`` costs ``O(n^3)``; the rules are intended for ``n`` up to a few tens.

References
----------
- G. H. Golub, J. H. Welsch, Calculation of Gauss quadrature rules, Math. Comp. 23, 221-230, 1969,
  doi:10.1090/S0025-5718-69-99647-1.
- M. G. Duffy, Quadrature over a pyramid or cube of integrands with a singularity at a vertex, SIAM J.
  Numer. Anal. 19, 1260-1262, 1982, doi:10.1137/0719090.
- D. A. Dunavant, High degree efficient symmetrical Gaussian quadrature rules for the triangle, Int. J.
  Numer. Meth. Eng. 21, 1129-1148, 1985, doi:10.1002/nme.1620210612 (background).
"""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

__all__ = ["QuadratureRule", "gauss_jacobi", "gauss_legendre", "quadrilateral_rule", "triangle_rule"]


class QuadratureRule(eqx.Module):
    """Final, plain. A quadrature rule on a reference cell.

    Parameters
    ----------
    points : Array of shape ``(q, dim)``
        Quadrature points in reference coordinates.
    weights : Array of shape ``(q,)``
        Quadrature weights.
    degree : int
        Static. The rule is exact for every polynomial of total (triangle) or per-variable
        (quadrilateral, interval) degree at most ``degree``.

    Examples
    --------
    >>> r = gauss_legendre(2)
    >>> r.points.shape, r.degree
    ((2, 1), 3)
    """

    points: Float[Array, "q dim"]
    weights: Float[Array, " q"]
    degree: int = eqx.field(static=True)


def _check_n(n: int) -> int:
    n = int(n)
    if n < 1:
        raise ValueError(f"n={n} must be >= 1")
    return n


def _gauss_jacobi_np(n: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Golub-Welsch in float64 NumPy: ascending nodes and weights of the Jacobi weight."""
    k = np.arange(n, dtype=np.float64)
    s = 2.0 * k + a + b
    diag = np.empty(n)
    diag[0] = (b - a) / (a + b + 2.0)
    if n > 1:
        kk = s[1:]
        diag[1:] = (b * b - a * a) / (kk * (kk + 2.0))
    off = np.empty(max(n - 1, 0))
    if n > 1:
        # k = 1 in closed form: the general factor (k + a + b) / (2k + a + b - 1) is 0/0 when a + b = -1
        off[0] = math.sqrt(4.0 * (1.0 + a) * (1.0 + b) / ((2.0 + a + b) ** 2 * (3.0 + a + b)))
        kr = k[2:]
        sr = s[2:]
        off[1:] = np.sqrt(4.0 * kr * (kr + a) * (kr + b) * (kr + a + b) / (sr**2 * (sr + 1.0) * (sr - 1.0)))
    jac = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    nodes, vecs = np.linalg.eigh(jac)
    mu0 = 2.0 ** (a + b + 1.0) * math.gamma(a + 1.0) * math.gamma(b + 1.0) / math.gamma(a + b + 2.0)
    return nodes, mu0 * vecs[0, :] ** 2


def gauss_jacobi(
    n: int, alpha: float | int = 0.0, beta: float | int = 0.0
) -> tuple[Float[Array, " n"], Float[Array, " n"]]:
    """Return the ``n``-point Gauss-Jacobi nodes (ascending) and weights on ``[-1, 1]``.

    Parameters
    ----------
    n : int
        Number of points, ``n >= 1``.
    alpha, beta : float
        Exponents of the weight ``(1 - x)^alpha (1 + x)^beta``, both ``> -1``.

    Returns
    -------
    nodes, weights : Arrays of shape ``(n,)``
        In the default float dtype.

    Raises
    ------
    ValueError
        If ``n < 1``, ``alpha <= -1`` or ``beta <= -1``.

    Notes
    -----
    Jacobi matrix of the monic recurrence (Golub and Welsch 1969): diagonal
    ``(b^2 - a^2) / ((2k + a + b)(2k + a + b + 2))`` for ``k >= 1`` and ``(b - a)/(a + b + 2)`` for
    ``k = 0``; off-diagonal
    ``sqrt(4k (k + a)(k + b)(k + a + b) / ((2k + a + b)^2 (2k + a + b + 1)(2k + a + b - 1)))``.
    Weights ``mu_0 v_{0j}^2`` with ``mu_0 = 2^{a+b+1} Gamma(a+1) Gamma(b+1) / Gamma(a+b+2)``.

    Examples
    --------
    >>> x, w = gauss_jacobi(1, 1.0, 0.0)
    >>> round(float(x[0]), 6), round(float(w[0]), 6)
    (-0.333333, 2.0)
    """
    n = _check_n(n)
    a, b = float(alpha), float(beta)
    if not a > -1.0:
        raise ValueError(f"alpha={a} must be > -1")
    if not b > -1.0:
        raise ValueError(f"beta={b} must be > -1")
    x, w = _gauss_jacobi_np(n, a, b)
    return jnp.asarray(x), jnp.asarray(w)


def gauss_legendre(n: int) -> QuadratureRule:
    """Return the ``n``-point Gauss-Legendre rule on ``[-1, 1]`` (points of shape ``(n, 1)``).

    Parameters
    ----------
    n : int
        Number of points, ``n >= 1``.

    Returns
    -------
    QuadratureRule
        Exact to degree ``2n - 1``.

    Raises
    ------
    ValueError
        If ``n < 1``.

    Notes
    -----
    ``gauss_jacobi(n, 0, 0)``; the error for ``x^{2n}`` is ``int pi_n^2`` with ``pi_n`` the monic
    Legendre polynomial (the rule annihilates ``pi_n^2``).

    Examples
    --------
    >>> [float(v) for v in gauss_legendre(1).weights]
    [2.0]
    """
    n = _check_n(n)
    x, w = _gauss_jacobi_np(n, 0.0, 0.0)
    return QuadratureRule(points=jnp.asarray(x[:, None]), weights=jnp.asarray(w), degree=2 * n - 1)


def triangle_rule(n: int) -> QuadratureRule:
    """Return the ``n^2``-point conical product rule on the reference triangle ``(0,0), (1,0), (0,1)``.

    Parameters
    ----------
    n : int
        Points per collapsed direction, ``n >= 1``.

    Returns
    -------
    QuadratureRule
        Points of shape ``(n^2, 2)`` (``u`` outer, ``v`` inner), exact to total degree ``2n - 1``.

    Raises
    ------
    ValueError
        If ``n < 1``.

    Notes
    -----
    Duffy map ``xi = u``, ``eta = v (1 - u)`` with Jacobian ``1 - u``:
    ``int_T f = int_0^1 int_0^1 f(u, v (1 - u)) (1 - u) dv du``. ``u = (1 + x)/2`` with ``x`` from
    ``gauss_jacobi(n, 1, 0)`` (weights divided by 4, absorbing ``1 - u = (1 - x)/2`` and ``du = dx/2``),
    ``v = (1 + y)/2`` with ``y`` from ``gauss_legendre(n)`` (weights divided by 2). A monomial of total
    degree ``d`` becomes a polynomial of degree at most ``d`` in ``u`` (after the factor ``1 - u`` is
    taken by the weight) and in ``v``, so the rule is exact for ``d <= 2n - 1``.

    Examples
    --------
    >>> r = triangle_rule(1)
    >>> [round(float(v), 6) for v in r.points[0]], float(r.weights[0])
    ([0.333333, 0.333333], 0.5)
    """
    n = _check_n(n)
    xu, wu = _gauss_jacobi_np(n, 1.0, 0.0)
    xv, wv = _gauss_jacobi_np(n, 0.0, 0.0)
    u = 0.5 * (1.0 + xu)
    v = 0.5 * (1.0 + xv)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    pts = np.stack([uu.ravel(), (vv * (1.0 - uu)).ravel()], axis=1)
    w = np.outer(wu / 4.0, wv / 2.0).ravel()
    return QuadratureRule(points=jnp.asarray(pts), weights=jnp.asarray(w), degree=2 * n - 1)


def quadrilateral_rule(n: int) -> QuadratureRule:
    """Return the ``n x n`` tensor Gauss-Legendre rule on ``[-1, 1]^2``.

    Parameters
    ----------
    n : int
        Points per direction, ``n >= 1``.

    Returns
    -------
    QuadratureRule
        Points of shape ``(n^2, 2)`` (``x`` outer, ``y`` inner), exact to degree ``2n - 1`` per variable.

    Raises
    ------
    ValueError
        If ``n < 1``.

    Notes
    -----
    ``Q(f) = sum_i sum_j w_i w_j f(x_i, x_j)`` with ``(x_i, w_i)`` from ``gauss_legendre(n)``.

    Examples
    --------
    >>> float(quadrilateral_rule(2).weights.sum())
    4.0
    """
    n = _check_n(n)
    x, w = _gauss_jacobi_np(n, 0.0, 0.0)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    return QuadratureRule(points=jnp.asarray(pts), weights=jnp.asarray(np.outer(w, w).ravel()), degree=2 * n - 1)
