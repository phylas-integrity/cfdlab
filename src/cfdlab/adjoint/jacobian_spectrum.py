r"""Singular values of the Jacobian of a map between real vectors, dense and randomized (Phase 11 section 3.6).

Discretization: none; the map ``f: R^n -> R^m`` is given and its Jacobian ``J = df/dx (x0)`` is decomposed.

- ``dense``: ``J = jax.jacfwd(f)(x0)`` (``n`` forward tangents in one ``vmap``) and
  ``numpy.linalg.svd(J, compute_uv=False)`` in float64 NumPy (forward-only decompositions run in float64 NumPy,
  section 2.1). Cost ``n`` JVPs and ``O(m n min(m, n))`` flops; exact to round-off.
- ``randomized``: Halko, Martinsson and Tropp (2011), Algorithm 4.4 (randomized subspace iteration) followed by
  Algorithm 5.1 (direct SVD of the small factor). ``J`` is never formed: ``J Omega`` is a ``vmap`` of ``jax.jvp``
  and ``J^T Q`` a ``vmap`` of one ``jax.vjp`` closure. Cost ``(1 + power_iters) l`` JVPs and
  ``(1 + power_iters) l`` VJPs with ``l = min(k + oversample, m, n)``.

Design order: not applicable. The dense values are exact up to round-off of the SVD (backward stable). The
randomized error in ``sigma_j`` is controlled by ``sigma_{k+1}`` and the decay ``(sigma_{k+p} / sigma_k)^(2 q + 1)``
of the trailing spectrum (Halko et al. 2011, Theorem 9.2 and Corollary 10.10); it is round-off when ``rank(J) <= l``.

AD modes: not claimed (a diagnostic; section 6). The result is a NumPy array and the function is not traceable.

Invariants: values are nonnegative and sorted in descending order; an orthogonal ``J`` gives ones; the dense and
randomized methods agree at round-off for fast-decaying spectra (unit tests on the heat propagator).

Limitations: the randomized method needs fast singular-value decay; on the slowly decaying heat step ``dt = 0.1``
(``sigma_19 / sigma_9 = 0.72``) its error at ``k = 8`` is 1.2e-2 with the defaults (section 3.6). The oversampling
is clamped to ``l <= min(m, n)``. ``f`` must map a 1-D real array to a 1-D real array (use
:func:`cfdlab.adjoint.realview.flatten_real` for complex states). Every call traces ``f`` again (eager driver).
"""

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

__all__ = ["jacobian_singular_values"]


def _validate(k: int | None, n: int, m: int, oversample: int, power_iters: int) -> int:
    """Check the static configuration and return the number of singular values ``k``."""
    full = min(n, m)
    kk = full if k is None else int(k)
    if kk < 1 or kk > full:
        raise ValueError(f"k must satisfy 1 <= k <= min(n, m) = {full}, got k = {k}")
    if oversample < 0:
        raise ValueError(f"oversample must be >= 0, got {oversample}")
    if power_iters < 0:
        raise ValueError(f"power_iters must be >= 0, got {power_iters}")
    return kk


def _orth(y: Float[Array, "r l"]) -> Float[Array, "r l"]:
    """Orthonormal basis of the column span of ``y`` (reduced QR)."""
    return jnp.linalg.qr(y, mode="reduced")[0]


def jacobian_singular_values(
    f: Callable[[Float[Array, " n"]], Float[Array, " m"]],
    x0: Float[Array, " n"],
    *,
    k: int | None = None,
    method: Literal["dense", "randomized"] = "dense",
    key: PRNGKeyArray | None = None,
    oversample: int = 10,
    power_iters: int = 2,
) -> Float[np.ndarray, " k"]:
    r"""Return the ``k`` largest singular values of the Jacobian ``J = df/dx (x0)``, in descending order.

    Parameters
    ----------
    f : Callable[[Float[Array, " n"]], Float[Array, " m"]]
        Differentiable map between real vectors (traceable by ``jax.jvp`` and ``jax.vjp``).
    x0 : Float[Array, " n"]
        Linearization point; its dtype sets the dtype of the tangents and of the random test matrix.
    k : int or None, optional
        Number of singular values, ``1 <= k <= min(n, m)``; all ``min(n, m)`` if ``None`` (default).
    method : {"dense", "randomized"}, optional
        ``"dense"`` (default) forms ``J`` by ``jax.jacfwd``; ``"randomized"`` uses only JVPs and VJPs.
    key : PRNGKeyArray or None, optional
        Key of the Gaussian test matrix; required by ``"randomized"``, ignored by ``"dense"``.
    oversample : int, optional
        Extra sketch columns ``p >= 0`` (default 10); the sketch has ``l = min(k + p, m, n)`` columns.
    power_iters : int, optional
        Subspace iterations ``q >= 0`` (default 2).

    Returns
    -------
    Float[np.ndarray, " k"]
        :math:`\sigma_1 \ge \dots \ge \sigma_k \ge 0` as a float64 NumPy array.

    Raises
    ------
    ValueError
        If ``k < 1`` or ``k > min(n, m)``, ``oversample < 0``, ``power_iters < 0``, or ``method == "randomized"``
        without ``key``.

    Notes
    -----
    Randomized method (Halko et al. 2011, Algorithms 4.4 and 5.1), with Gaussian :math:`\Omega \in R^{n \times l}`:

    .. math::

        Q_0 = \operatorname{orth}(J \Omega), \qquad
        Q_j = \operatorname{orth}\bigl(J \operatorname{orth}(J^T Q_{j-1})\bigr), \quad j = 1..q, \qquad
        B = Q_q^T J = (J^T Q_q)^T ,

    and the singular values of the ``l x n`` matrix ``B`` approximate those of ``J``, since
    :math:`J \approx Q_q Q_q^T J = Q_q B` and ``Q_q`` has orthonormal columns. The re-orthonormalization between
    the products with ``J`` and ``J^T`` keeps the small singular directions above round-off (Algorithm 4.4
    instead of the unstable power scheme 4.3).

    References
    ----------
    - Halko, N., Martinsson, P.-G. and Tropp, J. A. (2011). Finding structure with randomness: probabilistic
      algorithms for constructing approximate matrix decompositions. SIAM Review 53(2), 217-288.
      https://doi.org/10.1137/090771806
    """
    n = int(x0.shape[0])
    m = int(jax.eval_shape(f, x0).shape[0])
    kk = _validate(k, n, m, int(oversample), int(power_iters))
    if method == "dense":
        jac = jax.jacfwd(f)(x0)
        return np.linalg.svd(np.asarray(jac, dtype=np.float64), compute_uv=False)[:kk]
    if key is None:
        raise ValueError("key: method 'randomized' needs a PRNG key for the Gaussian test matrix")
    ell = min(kk + int(oversample), m, n)
    _, f_vjp = jax.vjp(f, x0)

    def j_mat(v: Float[Array, "n l"]) -> Float[Array, "m l"]:
        return jax.vmap(lambda c: jax.jvp(f, (x0,), (c,))[1], in_axes=1, out_axes=1)(v)

    def jt_mat(w: Float[Array, "m l"]) -> Float[Array, "n l"]:
        return jax.vmap(lambda c: f_vjp(c)[0], in_axes=1, out_axes=1)(w)

    omega = jax.random.normal(key, (n, ell), x0.dtype)
    q = _orth(j_mat(omega))
    for _ in range(int(power_iters)):
        q = _orth(j_mat(_orth(jt_mat(q))))
    b_t = jt_mat(q)
    return np.linalg.svd(np.asarray(b_t, dtype=np.float64).T, compute_uv=False)[:kk]
