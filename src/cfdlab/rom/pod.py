r"""Proper orthogonal decomposition (POD) in a weighted inner product (Phase 12 section 3.1).

Discretization: none; a snapshot matrix ``X`` (``n x m``, one raveled state per column) and the FOM cell measure
``w`` (``n``) define the inner product ``<x, y>_W = sum_i w_i x_i y_i``. Two equivalent constructions:

- ``pod_svd``: the thin SVD of ``W^{1/2} X = U Sigma Z^T`` in float64 NumPy and ``V = W^{-1/2} U``;
- ``pod_snapshots`` (method of snapshots, Sirovich 1987): ``eigh`` of ``K = X^T W X = Psi Lambda Psi^T`` and
  ``V = X Psi Lambda^{-1/2}`` over the eigenvalues above ``RANK_TOL * lambda_max``.

Both give ``W``-orthonormal modes ``V^T W V = I`` with ``sigma_k^2 = lambda_k`` the energy of mode ``k``.

Design order: not applicable (exact decompositions up to round-off). ``pod_svd`` is backward stable;
``pod_snapshots`` amplifies round-off by ``lambda_1 / lambda_r`` through ``Lambda^{-1/2}``, which ``RANK_TOL``
bounds by ``1e10``.

AD modes: ``project`` and ``reconstruct`` are linear ``jnp`` maps (jvp and reverse, traceable under ``jit`` and
``vmap``). ``pod_svd`` and ``pod_snapshots`` are forward-only NumPy setup, not differentiable and not traceable.

Invariants: ``V^T W V = I``; ``sum_k sigma_k^2 = ||X||_W^2`` for the full ``pod_svd`` basis; ``V V^T W x = x``
for every ``x`` in the column space of ``X``; singular values are nonnegative and descending.

Limitations: the modes are defined up to the sign of each column (LAPACK convention, no sign fixing). Truncated
decompositions keep only the retained singular values, so ``discarded_energy`` counts the energy of retained modes
beyond ``r``, not the energy outside the basis. The library has no batch axis; batch ``project`` by ``jax.vmap``.
"""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Scalar

__all__ = [
    "POD",
    "RANK_TOL",
    "discarded_energy",
    "energy_fraction",
    "pod_snapshots",
    "pod_svd",
    "project",
    "reconstruct",
]

RANK_TOL = 1e-10
"""Relative eigenvalue cut ``lambda_k > RANK_TOL * lambda_max`` of ``pod_snapshots`` (contract section 2.2)."""


class POD(eqx.Module):
    """POD basis record (final): ``W``-orthonormal modes, singular values and the weights of the inner product.

    Parameters
    ----------
    modes : Float[Array, "n r"]
        ``V`` with ``V^T W V = I``.
    singular_values : Float[Array, " r"]
        ``sigma_k >= 0``, descending; ``sigma_k^2`` is the energy of mode ``k``.
    weights : Float[Array, " n"]
        Positive weights ``w`` (the FOM cell measure), ``W = diag(w)``.
    """

    modes: Float[Array, "n r"]
    singular_values: Float[Array, " r"]
    weights: Float[Array, " n"]


def _setup(snapshots: Float[Array, "a b"], weights: Float[Array, " c"]) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return ``(X, w)`` as float64 NumPy arrays (independent axis names: the row check is here)."""
    x = np.asarray(snapshots, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.shape[0] != w.shape[0]:
        raise ValueError(f"snapshot rows ({x.shape[0]}) must equal len(weights) ({w.shape[0]})")
    if not bool(np.all(w > 0.0)):
        raise ValueError(f"weights must be positive, got min(weights) = {float(np.min(w))}")
    return x, w


def _check_rank(rank: int | None, full: int) -> int:
    """Return the number of kept columns: ``full`` for ``None``, else ``rank`` in ``1..full``."""
    if rank is None:
        return full
    if rank < 1 or rank > full:
        raise ValueError(f"rank must satisfy 1 <= rank <= {full}, got rank = {rank}")
    return int(rank)


def _check_r(r: int, rank: int) -> int:
    """Check ``0 <= r <= rank`` (number of leading modes used)."""
    if r < 0 or r > rank:
        raise ValueError(f"r must satisfy 0 <= r <= rank = {rank}, got r = {r}")
    return int(r)


def pod_svd(snapshots: Float[Array, "n m"], weights: Float[Array, " n"], rank: int | None = None) -> POD:
    r"""Return the POD of ``snapshots`` in the ``W``-inner product by the thin SVD of ``W^{1/2} X``.

    Parameters
    ----------
    snapshots : Float[Array, "n m"]
        Snapshot matrix ``X``, one raveled state per column.
    weights : Float[Array, " n"]
        Positive weights ``w`` of the inner product (FOM cell measure).
    rank : int or None, optional
        Number of kept modes, ``1 <= rank <= min(n, m)``; all ``min(n, m)`` if ``None`` (default).

    Returns
    -------
    POD
        Float64 modes ``V`` (``n x rank``), singular values and weights.

    Raises
    ------
    ValueError
        If a weight is not positive, the snapshot rows differ from ``len(weights)``, or ``rank`` is out of range.

    Notes
    -----
    With :math:`W = \operatorname{diag}(w)`,

    .. math::

        W^{1/2} X = U \Sigma Z^T, \qquad V = W^{-1/2} U, \qquad V^T W V = U^T U = I,

    and :math:`\sum_k \sigma_k^2 = \|W^{1/2} X\|_F^2 = \|X\|_W^2`. The SVD runs in float64 NumPy
    (``full_matrices=False``); the result is not differentiable.

    References
    ----------
    - Sirovich, L. (1987). Turbulence and the dynamics of coherent structures, part I: coherent structures.
      Q. Appl. Math. 45(3), 561-571. https://doi.org/10.1090/qam/910462
    - Holmes, P., Lumley, J. L., Berkooz, G. and Rowley, C. W. (2012). Turbulence, Coherent Structures, Dynamical
      Systems and Symmetry, 2nd ed., ch. 3. Cambridge University Press. https://doi.org/10.1017/CBO9780511919701

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> pod = pod_svd(jnp.eye(2), jnp.asarray([1.0, 4.0]))
    >>> [float(s) for s in pod.singular_values]
    [2.0, 1.0]
    """
    x, w = _setup(snapshots, weights)
    kk = _check_rank(rank, min(x.shape))
    sw = np.sqrt(w)
    u, s, _ = np.linalg.svd(sw[:, None] * x, full_matrices=False)
    v = u[:, :kk] / sw[:, None]
    return POD(modes=jnp.asarray(v), singular_values=jnp.asarray(s[:kk]), weights=jnp.asarray(w))


def pod_snapshots(snapshots: Float[Array, "n m"], weights: Float[Array, " n"], rank: int | None = None) -> POD:
    r"""Return the POD of ``snapshots`` by the method of snapshots (``eigh`` of the ``m x m`` Gram matrix).

    Parameters
    ----------
    snapshots : Float[Array, "n m"]
        Snapshot matrix ``X``, one raveled state per column.
    weights : Float[Array, " n"]
        Positive weights ``w`` of the inner product (FOM cell measure).
    rank : int or None, optional
        Number of kept modes, ``1 <= rank <= r_s`` with ``r_s`` the numerical rank (eigenvalues above
        ``RANK_TOL * lambda_max``); all ``r_s`` if ``None`` (default).

    Returns
    -------
    POD
        Float64 modes ``V`` (``n x rank``), ``sigma_k = sqrt(lambda_k)`` and weights.

    Raises
    ------
    ValueError
        If a weight is not positive, the snapshot rows differ from ``len(weights)``, or ``rank`` is outside
        ``1..min(n, m)`` or above the numerical rank.

    Notes
    -----
    .. math::

        K = X^T W X = \Psi \Lambda \Psi^T, \qquad V = X \Psi \Lambda^{-1/2}, \qquad
        V^T W V = \Lambda^{-1/2} \Psi^T K \Psi \Lambda^{-1/2} = I,

    over the eigenvalues :math:`\lambda_k > \mathrm{RANK\_TOL}\,\lambda_1` (``RANK_TOL = 1e-10``). The factor
    :math:`\Lambda^{-1/2}` amplifies round-off by up to :math:`\lambda_1 / \lambda_r \le 10^{10}`; prefer
    :func:`pod_svd` when orthonormality at round-off matters. Cost :math:`O(n m^2)`, cheaper than the SVD for
    :math:`m \ll n`. The decomposition runs in float64 NumPy and is not differentiable.

    References
    ----------
    - Sirovich, L. (1987). Turbulence and the dynamics of coherent structures, part I: coherent structures.
      Q. Appl. Math. 45(3), 561-571. https://doi.org/10.1090/qam/910462

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> pod = pod_snapshots(jnp.eye(2), jnp.asarray([1.0, 4.0]))
    >>> [round(float(s), 6) for s in pod.singular_values]
    [2.0, 1.0]
    """
    x, w = _setup(snapshots, weights)
    _check_rank(rank, min(x.shape))
    k = x.T @ (w[:, None] * x)
    lam, psi = np.linalg.eigh(0.5 * (k + k.T))
    order = np.argsort(lam)[::-1]
    lam, psi = lam[order], psi[:, order]
    r_s = int(np.sum(lam > RANK_TOL * lam[0])) if lam[0] > 0.0 else 0
    if r_s == 0:
        raise ValueError("snapshots have numerical rank 0 (all eigenvalues of X^T W X are zero)")
    kk = r_s if rank is None else int(rank)
    if kk > r_s:
        raise ValueError(f"rank = {rank} is above the numerical rank {r_s} (RANK_TOL = {RANK_TOL})")
    sig = np.sqrt(lam[:kk])
    v = (x @ psi[:, :kk]) / sig[None, :]
    return POD(modes=jnp.asarray(v), singular_values=jnp.asarray(sig), weights=jnp.asarray(w))


def project(pod: POD, u: Float[Array, "*shape"], r: int | None = None) -> Float[Array, " r"]:
    r"""Return the ``W``-orthogonal projection coefficients ``a = V_r^T W ravel(u)`` on the first ``r`` modes.

    Parameters
    ----------
    pod : POD
        Basis record.
    u : Float[Array, "*shape"]
        State with ``n`` entries in total (raveled in C order).
    r : int or None, optional
        Number of leading modes, ``0 <= r <= rank``; all modes if ``None`` (default).

    Returns
    -------
    Float[Array, " r"]
        Coefficients in the dtype of ``u``.

    Raises
    ------
    ValueError
        If ``u.size != n`` or ``r`` is outside ``0..rank``.

    Notes
    -----
    :math:`a_k = \langle v_k, u \rangle_W = \sum_i w_i V_{ik} u_i`. Linear in ``u``: jvp and reverse mode are
    exact; the basis is cast to the dtype of ``u``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> pod = pod_svd(jnp.eye(2), jnp.asarray([1.0, 4.0]))
    >>> project(pod, jnp.asarray([1.0, 1.0])).shape
    (2,)
    """
    n, rank = pod.modes.shape
    if u.size != n:
        raise ValueError(f"state size u.size = {u.size} must equal the number of basis rows n = {n}")
    rr = rank if r is None else _check_r(r, rank)
    v = pod.modes[:, :rr].astype(u.dtype)
    return v.T @ (pod.weights.astype(u.dtype) * jnp.ravel(u))


def reconstruct(pod: POD, a: Float[Array, " r"], shape: tuple[int, ...]) -> Float[Array, "*shape"]:
    r"""Return the state ``V_r a`` reshaped to ``shape``, with ``r = len(a)`` leading modes.

    Parameters
    ----------
    pod : POD
        Basis record.
    a : Float[Array, " r"]
        Coefficients, ``0 <= r <= rank``.
    shape : tuple of int
        State shape with ``prod(shape) == n``.

    Returns
    -------
    Float[Array, "*shape"]
        Reconstructed state in the dtype of ``a``.

    Raises
    ------
    ValueError
        If ``len(a)`` is above ``rank`` or ``prod(shape) != n``.

    Notes
    -----
    :math:`u = \sum_{k \le r} a_k v_k`; for ``r = rank`` and ``u`` in the span of the basis,
    ``reconstruct(pod, project(pod, u), u.shape) = u``. Linear in ``a``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> pod = pod_svd(jnp.eye(2), jnp.asarray([1.0, 4.0]))
    >>> reconstruct(pod, jnp.asarray([0.0, 0.0]), (2,)).shape
    (2,)
    """
    n, rank = pod.modes.shape
    rr = _check_r(int(a.shape[0]), rank)
    size = math.prod(shape)
    if size != n:
        raise ValueError(f"shape {shape} has {size} entries, must equal the number of basis rows n = {n}")
    return jnp.reshape(pod.modes[:, :rr].astype(a.dtype) @ a, shape)


def discarded_energy(pod: POD, r: int) -> Scalar:
    r"""Return the energy of the retained modes beyond ``r``, :math:`E_r = \sum_{k > r} \sigma_k^2`.

    Parameters
    ----------
    pod : POD
        Basis record.
    r : int
        Number of kept modes, ``0 <= r <= rank``.

    Returns
    -------
    Scalar
        :math:`E_r \ge 0`; ``E_rank = 0`` and ``E_0`` is the total retained energy.

    Raises
    ------
    ValueError
        If ``r`` is outside ``0..rank``.

    Notes
    -----
    The POD truncation error of the snapshots (Kunisch and Volkwein 2001) is
    :math:`\sum_j \|x_j - V_r V_r^T W x_j\|_W^2 = E_r` for a full ``pod_svd`` basis.

    References
    ----------
    - Kunisch, K. and Volkwein, S. (2001). Galerkin proper orthogonal decomposition methods for parabolic problems.
      Numer. Math. 90, 117-148. https://doi.org/10.1007/s002110100282

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> float(discarded_energy(pod_svd(jnp.eye(2), jnp.asarray([1.0, 4.0])), 1))
    1.0
    """
    rr = _check_r(r, int(pod.singular_values.shape[0]))
    return jnp.sum(jnp.square(pod.singular_values[rr:]))


def energy_fraction(pod: POD) -> Float[Array, " r"]:
    r"""Return the cumulative energy fraction :math:`\sum_{j \le k} \sigma_j^2 / \sum_j \sigma_j^2`, ``k = 1..rank``.

    Parameters
    ----------
    pod : POD
        Basis record (at least one nonzero singular value).

    Returns
    -------
    Float[Array, " r"]
        Nondecreasing fractions ending at 1.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> [round(float(f), 6) for f in energy_fraction(pod_svd(jnp.eye(2), jnp.asarray([1.0, 4.0])))]
    [0.8, 1.0]
    """
    e = jnp.square(pod.singular_values)
    return jnp.cumsum(e) / jnp.sum(e)
