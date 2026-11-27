"""Nodal DG reference triangle: warp-and-blend nodes, orthonormal Dubiner basis, derivative, mass and lift matrices.

Discretization
    Reference triangle ``(-1,-1), (1,-1), (-1,1)`` (Hesthaven and Warburton 2008, ch. 6). Nodes by warp and blend
    (Warburton 2006) with blending parameter ``alpha = 0``: equidistant barycentric nodes are displaced along the
    three edge directions by ``b_k w(t_k)``, ``b_1 = 4 L2 L3`` (and cyclic), with the 1D warp
    ``w(t) = sum_i (rGLL_i - req_i) l^eq_i(t) / (1 - t^2)`` that maps equidistant to GLL points; the edge nodes
    are the GLL points. Orthonormal Dubiner basis ``psi_ij = sqrt(2) P_i(a) P_j^{(2i+1,0)}(b) (1 - b)^i`` on the
    collapsed coordinates ``a = 2(1 + r)/(1 - s) - 1``, ``b = s`` (``a = -1`` at ``s = 1``), with orthonormal
    Jacobi polynomials; ``V_kl = psi_l(r_k, s_k)``, ``Dr = Vr V^{-1}``, ``Ds = Vs V^{-1}``,
    ``M = (V V^T)^{-1}``, ``lift = M^{-1} E`` with ``E`` the three 1D face mass matrices placed on the face nodes.
    Face ``f`` is the edge from vertex ``f`` to vertex ``f + 1`` (mod 3), its nodes listed counterclockwise.
Design order
    ``Dr``, ``Ds`` are exact on polynomials of total degree ``p``; ``M`` and ``lift`` are exact for degree-``p``
    interpolants (no quadrature).
AD modes
    None claimed: nodes and matrices are setup-time float64 NumPy constants (cast with ``jnp.asarray``).
Invariants
    ``V`` columns orthonormal in ``L2(T)``; ``1^T M lift`` equals the 1D GLL weights on every face (the
    conservation identity of ``cfdlab.dg.operators``); edge nodes are GLL points; measured ``cond(V)`` 2.00 to 13.97
    for ``p = 1..8``.
Limitations
    ``order <= 8`` (``cond(V)`` measured to ``p = 8``; the alpha-optimized nodes are out of scope, so higher orders
    raise ValueError). 2D triangles only.

References
----------
- J. S. Hesthaven, T. Warburton, Nodal Discontinuous Galerkin Methods: Algorithms, Analysis, and Applications,
  Springer, 2008, ch. 6, doi:10.1007/978-0-387-72067-8.
- T. Warburton, An explicit construction of interpolation nodes on the simplex, J. Eng. Math. 56, 247-262, 2006,
  doi:10.1007/s10665-006-9086-6.
"""

import math
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from cfdlab.sem.gll import gll_nodes_weights

__all__ = ["ReferenceTriangle", "dubiner_vandermonde", "warp_blend_nodes"]

_MAX_ORDER = 8


def _check_order(order: int, upper: int | None = None) -> int:
    order = int(order)
    if order < 1:
        raise ValueError(f"order={order} must be at least 1")
    if upper is not None and order > upper:
        raise ValueError(f"order={order} exceeds {upper} (cond(V) is measured to p = {upper})")
    return order


def _jacobi(x: np.ndarray, alpha: float, beta: float, n: int) -> np.ndarray:
    """Orthonormal Jacobi polynomial ``P_n^{(alpha, beta)}`` (weight ``(1-x)^alpha (1+x)^beta`` on ``[-1, 1]``)."""
    ab = alpha + beta
    g0 = 2.0 ** (ab + 1) / (ab + 1) * math.gamma(alpha + 1) * math.gamma(beta + 1) / math.gamma(ab + 1)
    p0 = np.full_like(x, 1.0 / math.sqrt(g0))
    if n == 0:
        return p0
    g1 = (alpha + 1) * (beta + 1) / (ab + 3) * g0
    p1 = ((ab + 2) * x / 2 + (alpha - beta) / 2) / math.sqrt(g1)
    a_old = 2.0 / (2 + ab) * math.sqrt((alpha + 1) * (beta + 1) / (ab + 3))
    for i in range(1, n):
        h1 = 2 * i + ab
        a_new = (
            2.0
            / (h1 + 2)
            * math.sqrt((i + 1) * (i + 1 + ab) * (i + 1 + alpha) * (i + 1 + beta) / ((h1 + 1) * (h1 + 3)))
        )
        b_new = -(alpha**2 - beta**2) / (h1 * (h1 + 2))
        p0, p1 = p1, (-a_old * p0 + (x - b_new) * p1) / a_new
        a_old = a_new
    return p1


def _grad_jacobi(x: np.ndarray, alpha: float, beta: float, n: int) -> np.ndarray:
    """Return the derivative ``sqrt(n (n + alpha + beta + 1)) P_{n-1}^{(alpha+1, beta+1)}`` of ``P_n``."""
    if n == 0:
        return np.zeros_like(x)
    return math.sqrt(n * (n + alpha + beta + 1)) * _jacobi(x, alpha + 1, beta + 1, n - 1)


def _vandermonde1d(p: int, x: np.ndarray) -> np.ndarray:
    return np.stack([_jacobi(x, 0.0, 0.0, j) for j in range(p + 1)], axis=1)


def _warp_factor(p: int, t: np.ndarray) -> np.ndarray:
    """1D warp ``w(t) = (I_eq (rGLL - req))(t) / (1 - t^2)`` (zero at ``t = +-1``)."""
    req = np.linspace(-1.0, 1.0, p + 1)
    veq = _vandermonde1d(p, req)
    pmat = _vandermonde1d(p, t).T  # (p + 1, n)
    lmat = np.linalg.solve(veq.T, pmat)  # equidistant Lagrange values l^eq_i(t)
    warp = lmat.T @ (np.asarray(gll_nodes_weights(p)[0], dtype=np.float64) - req)
    interior = np.abs(t) < 1.0 - 1e-10
    return np.where(interior, warp / np.where(interior, 1.0 - t * t, 1.0), 0.0)


def _nodes_np(p: int) -> tuple[np.ndarray, np.ndarray]:
    """Warp-and-blend nodes (alpha = 0) on the reference triangle, in float64."""
    l1_list, l3_list = [], []
    for n in range(p + 1):
        for m in range(p + 1 - n):
            l1_list.append(n / p)
            l3_list.append(m / p)
    l1, l3 = np.array(l1_list), np.array(l3_list)
    l2 = 1.0 - l1 - l3
    x = -l2 + l3  # equilateral triangle coordinates
    y = (-l2 - l3 + 2.0 * l1) / math.sqrt(3.0)
    warps = (
        4.0 * l2 * l3 * _warp_factor(p, l3 - l2),
        4.0 * l1 * l3 * _warp_factor(p, l1 - l3),
        4.0 * l1 * l2 * _warp_factor(p, l2 - l1),
    )
    for k, w in enumerate(warps):
        x = x + math.cos(2.0 * math.pi * k / 3.0) * w
        y = y + math.sin(2.0 * math.pi * k / 3.0) * w
    b1 = (math.sqrt(3.0) * y + 1.0) / 3.0
    b2 = (-3.0 * x - math.sqrt(3.0) * y + 2.0) / 6.0
    b3 = (3.0 * x - math.sqrt(3.0) * y + 2.0) / 6.0
    return -b2 + b3 - b1, -b2 - b3 + b1


def warp_blend_nodes(order: int) -> tuple[Float[Array, " np"], Float[Array, " np"]]:
    """Return the ``(p + 1)(p + 2)/2`` warp-and-blend nodes (blending ``alpha = 0``) of the reference triangle.

    Parameters
    ----------
    order : int
        Polynomial order ``p >= 1``.

    Returns
    -------
    r, s : Array of shape ``(np,)``
        Node coordinates, ordered by rows of constant ``s`` (bottom to top), ``r`` increasing in a row.

    Raises
    ------
    ValueError
        If ``order < 1``.

    Notes
    -----
    Equidistant barycentric nodes ``L1 = n/p``, ``L3 = m/p``, ``L2 = 1 - L1 - L3`` are mapped to the equilateral
    triangle and displaced by ``sum_k b_k w(t_k) (cos(2 pi k/3), sin(2 pi k/3))`` with ``b_1 = 4 L2 L3``,
    ``t_1 = L3 - L2`` (and cyclic); with ``alpha = 0`` no tabulated optimization constant enters (Warburton 2006).

    Examples
    --------
    >>> r, s = warp_blend_nodes(1)
    >>> [float(v) for v in r], [float(v) for v in s]
    ([-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0])
    """
    r, s = _nodes_np(_check_order(order))
    return jnp.asarray(r), jnp.asarray(s)


def _dubiner_np(p: int, r: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Values and ``r``-, ``s``-derivatives of the orthonormal Dubiner basis at ``(r, s)`` (float64)."""
    top = np.abs(1.0 - s) < 1e-14
    a = np.where(top, -1.0, 2.0 * (1.0 + r) / np.where(top, 1.0, 1.0 - s) - 1.0)
    b = s
    v, vr, vs = [], [], []
    for i in range(p + 1):
        for j in range(p + 1 - i):
            fa, dfa = _jacobi(a, 0.0, 0.0, i), _grad_jacobi(a, 0.0, 0.0, i)
            gb, dgb = _jacobi(b, 2.0 * i + 1, 0.0, j), _grad_jacobi(b, 2.0 * i + 1, 0.0, j)
            half = 0.5 * (1.0 - b)
            v.append(math.sqrt(2.0) * fa * gb * (1.0 - b) ** i)
            pre = half ** (i - 1) if i > 0 else np.ones_like(b)
            dr = dfa * gb * pre
            ds = dfa * gb * (0.5 * (1.0 + a)) * pre
            tmp = dgb * half**i
            if i > 0:
                tmp = tmp - 0.5 * i * gb * pre
            ds = ds + fa * tmp
            vr.append(2.0 ** (i + 0.5) * dr)
            vs.append(2.0 ** (i + 0.5) * ds)
    return np.stack(v, axis=1), np.stack(vr, axis=1), np.stack(vs, axis=1)


def dubiner_vandermonde(order: int, r: Float[Array, " q"], s: Float[Array, " q"]) -> tuple[Any, Any, Any]:
    """Return the Dubiner Vandermonde matrix and its ``r``, ``s`` derivatives at the points ``(r, s)``.

    Parameters
    ----------
    order : int
        Polynomial order ``p >= 1``; the basis has ``(p + 1)(p + 2)/2`` members ordered ``(i, j)``, ``j`` inner.
    r, s : Array of shape ``(q,)``
        Points of the reference triangle (concrete).

    Returns
    -------
    V, Vr, Vs : Array of shape ``(q, np)``
        ``psi_l``, ``d psi_l / dr`` and ``d psi_l / ds`` at the points (default float).

    Raises
    ------
    ValueError
        If ``order < 1``.

    Notes
    -----
    ``psi_ij(r, s) = sqrt(2) P_i(a) P_j^{(2i+1,0)}(b) (1 - b)^i`` with orthonormal Jacobi polynomials, so
    ``int_T psi_ij psi_kl = delta`` on the reference triangle (area 2). Gradients by the chain rule through
    ``a = 2(1 + r)/(1 - s) - 1``, ``b = s`` (Hesthaven and Warburton 2008, section 6.1).
    """
    v, vr, vs = _dubiner_np(_check_order(order), np.asarray(r, np.float64), np.asarray(s, np.float64))
    return jnp.asarray(v), jnp.asarray(vr), jnp.asarray(vs)


def _face_nodes_np(p: int, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Node indices of faces (v0, v1), (v1, v2), (v2, v0), each listed counterclockwise."""
    tol = 1e-10
    f0 = np.flatnonzero(np.abs(s + 1.0) < tol)
    f0 = f0[np.argsort(r[f0])]  # r increasing
    f1 = np.flatnonzero(np.abs(r + s) < tol)
    f1 = f1[np.argsort(s[f1])]  # from (1, -1) to (-1, 1)
    f2 = np.flatnonzero(np.abs(r + 1.0) < tol)
    f2 = f2[np.argsort(-s[f2])]  # from (-1, 1) to (-1, -1)
    faces = np.stack([f0, f1, f2])
    if faces.shape != (3, p + 1):
        raise ValueError(f"face node search found {faces.shape}, expected (3, {p + 1})")  # internal consistency
    return faces


class ReferenceTriangle(eqx.Module):
    """Final, plain. Nodal DG reference triangle of order ``p`` (warp-and-blend nodes, ``alpha = 0``).

    Parameters
    ----------
    order : int
        Polynomial order, ``1 <= p <= 8`` (static).

    Attributes
    ----------
    r, s : Array of shape ``(np,)``
        Nodes, ``np = (p + 1)(p + 2)/2``.
    Dr, Ds : Array of shape ``(np, np)``
        ``Vr V^{-1}`` and ``Vs V^{-1}``.
    M : Array of shape ``(np, np)``
        Mass matrix ``(V V^T)^{-1}``.
    lift : Array of shape ``(np, 3 nfp)``
        ``M^{-1} E``; column block ``f`` belongs to face ``f`` (``nfp = p + 1``).
    face_nodes : Array of shape ``(3, nfp)``
        Node indices of each face, counterclockwise.

    Raises
    ------
    ValueError
        If ``order < 1`` or ``order > 8``.

    Notes
    -----
    ``E[face_nodes[f], f nfp + j] = (M_1D)_{ij}``, the mass matrix of the 1D orthonormal Legendre basis at the face
    nodes in the face parameter ``t in [-1, 1]`` (the Jacobian of the face, ``sJ``, is applied by the mesh).

    Examples
    --------
    >>> ref = ReferenceTriangle(2)
    >>> ref.r.shape, ref.lift.shape
    ((6,), (6, 9))
    """

    order: int = eqx.field(static=True)
    r: Float[Array, " np"]
    s: Float[Array, " np"]
    Dr: Float[Array, "np np"]
    Ds: Float[Array, "np np"]
    M: Float[Array, "np np"]
    lift: Float[Array, "np nfp3"]
    face_nodes: Int[Array, "3 nfp"]

    def __init__(self, order: int) -> None:
        p = _check_order(order, _MAX_ORDER)
        r, s = _nodes_np(p)
        v, vr, vs = _dubiner_np(p, r, s)
        vinv = np.linalg.inv(v)
        minv = v @ v.T
        m = vinv.T @ vinv
        faces = _face_nodes_np(p, r, s)
        e = np.zeros((r.size, 3 * (p + 1)))
        for f in range(3):
            pts = np.stack([r[faces[f]], s[faces[f]]], axis=1)
            t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            t = 2.0 * t / t[-1] - 1.0  # face parameter in [-1, 1]
            v1 = _vandermonde1d(p, t)
            m1 = np.linalg.inv(v1 @ v1.T)
            e[np.ix_(faces[f], np.arange(f * (p + 1), (f + 1) * (p + 1)))] = m1
        self.order = p
        self.r = jnp.asarray(r)
        self.s = jnp.asarray(s)
        self.Dr = jnp.asarray(vr @ vinv)
        self.Ds = jnp.asarray(vs @ vinv)
        self.M = jnp.asarray(0.5 * (m + m.T))
        self.lift = jnp.asarray(minv @ e)
        self.face_nodes = jnp.asarray(faces)
