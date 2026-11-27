"""Fifth-order WENO reconstruction: WENO5-JS (Jiang and Shu 1996) and WENO-Z (Borges et al. 2008).

Discretization
    For the right face of cell ``i`` with ``(a, b, c, d, e) = (w_{i-2}, ..., w_{i+2})``: candidate values
    ``p_0 = (2a - 7b + 11c)/6``, ``p_1 = (-b + 5c + 2d)/6``, ``p_2 = (2c + 5d - e)/6``; smoothness
    indicators ``beta_0 = 13/12 (a - 2b + c)^2 + 1/4 (a - 4b + 3c)^2``, ``beta_1 = 13/12 (b - 2c + d)^2 +
    1/4 (b - d)^2``, ``beta_2 = 13/12 (c - 2d + e)^2 + 1/4 (3c - 4d + e)^2``; ideal weights ``d = (1, 6,
    3)/10``. JS: ``alpha_k = d_k/(eps + beta_k)^2``. Z: ``alpha_k = d_k (1 + (tau_5/(beta_k + eps))^q)``,
    ``tau_5 = |beta_0 - beta_2|``. Value ``sum_k alpha_k p_k / sum_k alpha_k``. The left face of cell
    ``i`` is the same function of the mirrored neighbours ``(e, d, c, b, a)``, so mirror symmetry holds
    bitwise. ``eps`` is applied as ``max(eps, finfo(dtype).tiny)`` at trace time: ``1e-40`` flushes to 0
    in float32 on XLA CPU (section 2.1 of the Phase 03 contract).

Design order
    5 on smooth data (exact for quadratics, since every candidate is); with ``eps >> beta`` the weights
    are ``d`` and the scheme equals ``UpwindLinear(5)``.

AD modes
    ``jvp`` and ``vjp``: smooth rational functions of the data (``eps > 0``).

Invariants
    Mirror symmetry; weights positive and summing to one.

Limitations
    Component-wise (no characteristic decomposition, open question Q6). WENO5-JS loses order at
    critical points (Henrick, Aslam and Powers 2005); not visible at the Phase 03 levels with
    ``eps = 1e-6``. In float32, WENO-Z with ``beta_k = 0 < tau_5`` gives ``tau_5/tiny``, finite only
    for ``tau_5 < 4``.

References
----------
- Jiang, G.-S., and Shu, C.-W. (1996). Efficient implementation of weighted ENO schemes.
  doi:10.1006/jcph.1996.0130
- Borges, R., Carmona, M., Costa, B., and Don, W. S. (2008). An improved weighted essentially
  non-oscillatory scheme for hyperbolic conservation laws. doi:10.1016/j.jcp.2007.11.038
- Henrick, A. K., Aslam, T. D., and Powers, J. M. (2005). Mapped weighted essentially
  non-oscillatory schemes. doi:10.1016/j.jcp.2005.01.023
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.fv.reconstruction.constant import AbstractReconstruction, cells, check_padded

__all__ = ["WENO5JS", "WENO5Z"]

_Arr = Float[Array, "n2 ncomp"]
_D = (0.1, 0.6, 0.3)


def _candidates(a: _Arr, b: _Arr, c: _Arr, d: _Arr, e: _Arr) -> tuple[list[_Arr], list[_Arr]]:
    """Return the candidate values ``p_k`` and smoothness indicators ``beta_k`` of Jiang and Shu (1996)."""
    p = [(2.0 * a - 7.0 * b + 11.0 * c) / 6.0, (-b + 5.0 * c + 2.0 * d) / 6.0, (2.0 * c + 5.0 * d - e) / 6.0]
    beta = [
        13.0 / 12.0 * (a - 2.0 * b + c) ** 2 + 0.25 * (a - 4.0 * b + 3.0 * c) ** 2,
        13.0 / 12.0 * (b - 2.0 * c + d) ** 2 + 0.25 * (b - d) ** 2,
        13.0 / 12.0 * (c - 2.0 * d + e) ** 2 + 0.25 * (3.0 * c - 4.0 * d + e) ** 2,
    ]
    return p, beta


def _combine(p: list[_Arr], alpha: list[_Arr]) -> _Arr:
    """Return ``sum_k alpha_k p_k / sum_k alpha_k``."""
    return (alpha[0] * p[0] + alpha[1] * p[1] + alpha[2] * p[2]) / (alpha[0] + alpha[1] + alpha[2])


def _eps(eps: float, w: Float[Array, "m ncomp"]) -> float:
    """Return ``max(eps, finfo(dtype).tiny)`` (positive in every dtype)."""
    return max(eps, float(jnp.finfo(w.dtype).tiny))


def _faces(w: Float[Array, "m ncomp"], halo: int) -> tuple[tuple[_Arr, ...], tuple[_Arr, ...]]:
    """Return the neighbours ``(w_{i-2}, ..., w_{i+2})`` and their mirror image for every face cell."""
    nb = tuple(cells(w, halo, k) for k in (-2, -1, 0, 1, 2))
    return nb, nb[::-1]


class WENO5JS(AbstractReconstruction):
    """Final. WENO5 with the Jiang-Shu weights.

    Parameters
    ----------
    eps : float
        Regularization ``> 0``; Jiang and Shu use ``1e-6``.

    Raises
    ------
    ValueError
        If ``eps <= 0``.

    Notes
    -----
    ``alpha_k = d_k/(eps + beta_k)^2``, ``d = (1, 6, 3)/10``.

    References
    ----------
    - Jiang and Shu (1996). doi:10.1006/jcph.1996.0130

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> wm, _ = WENO5JS(1e-6)(jnp.full((7, 1), 2.0))
    >>> wm[:, 0].tolist()
    [2.0, 2.0]
    """

    eps: float = eqx.field(static=True)
    order: int = eqx.field(static=True, init=False, default=5)
    halo: int = eqx.field(static=True, init=False, default=3)

    def __init__(self, eps: float | int) -> None:
        self.eps = float(eps)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not self.eps > 0.0:
            raise ValueError(f"WENO5JS eps must be > 0, got {self.eps}")

    def _value(self, nb: tuple[_Arr, ...], eps: float) -> _Arr:
        p, beta = _candidates(*nb)
        return _combine(p, [dk / (eps + bk) ** 2 for dk, bk in zip(_D, beta, strict=True)])

    def __call__(self, w: Float[Array, "m ncomp"]) -> tuple[Float[Array, "nf ncomp"], Float[Array, "nf ncomp"]]:
        """Return ``(w_minus, w_plus)`` of WENO5-JS."""
        check_padded(w, self.halo)
        eps = _eps(self.eps, w)
        nb, mirror = _faces(w, self.halo)
        return self._value(nb, eps)[:-1], self._value(mirror, eps)[1:]


class WENO5Z(AbstractReconstruction):
    """Final. WENO5 with the WENO-Z weights of Borges, Carmona, Costa and Don (2008).

    Parameters
    ----------
    eps : float
        Regularization ``> 0``; Borges et al. use ``1e-40``.
    q : int
        Power ``>= 1``; Borges et al. use 1.

    Raises
    ------
    ValueError
        If ``eps <= 0`` or ``q < 1``.

    Notes
    -----
    ``alpha_k = d_k (1 + (tau_5/(beta_k + eps))^q)``, ``tau_5 = |beta_0 - beta_2|``.

    References
    ----------
    - Borges et al. (2008). doi:10.1016/j.jcp.2007.11.038

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> wm, _ = WENO5Z(1e-40, 1)(jnp.full((7, 1), 2.0))
    >>> wm[:, 0].tolist()
    [2.0, 2.0]
    """

    eps: float = eqx.field(static=True)
    q: int = eqx.field(static=True)
    order: int = eqx.field(static=True, init=False, default=5)
    halo: int = eqx.field(static=True, init=False, default=3)

    def __init__(self, eps: float | int, q: int) -> None:
        self.eps = float(eps)
        self.q = q

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not self.eps > 0.0:
            raise ValueError(f"WENO5Z eps must be > 0, got {self.eps}")
        if self.q < 1:
            raise ValueError(f"WENO5Z q must be >= 1, got {self.q}")

    def _value(self, nb: tuple[_Arr, ...], eps: float) -> _Arr:
        p, beta = _candidates(*nb)
        tau = jnp.abs(beta[0] - beta[2])
        return _combine(p, [dk * (1.0 + (tau / (bk + eps)) ** self.q) for dk, bk in zip(_D, beta, strict=True)])

    def __call__(self, w: Float[Array, "m ncomp"]) -> tuple[Float[Array, "nf ncomp"], Float[Array, "nf ncomp"]]:
        """Return ``(w_minus, w_plus)`` of WENO-Z."""
        check_padded(w, self.halo)
        eps = _eps(self.eps, w)
        nb, mirror = _faces(w, self.halo)
        return self._value(nb, eps)[:-1], self._value(mirror, eps)[1:]
