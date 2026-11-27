"""MUSCL piecewise-linear reconstruction with an injected slope limiter.

Discretization
    ``slope_i = limiter.slope(w_i - w_{i-1}, w_{i+1} - w_i)``, ``w_minus_{i+1/2} = w_i + slope_i/2``,
    ``w_plus_{i-1/2} = w_i - slope_i/2`` (van Leer 1979), component-wise. Euler rows pass primitive
    variables (docs/decisions/fv.md (i)).

Design order
    2 on smooth monotone data (``phi(1) = 1``); the limiter clips to first order at extrema.

AD modes
    ``jvp`` and ``vjp``, piecewise: the limiter's ``min``, ``max``, ``abs`` and sign switches are kinks.

Invariants
    With a slope in the Sweby region (``|slope| <= 2 min(|a|, |b|)``, zero unless ``a b > 0``) every face
    value lies between the two cell averages that share the face; mirror symmetry.

Limitations
    Component-wise limiting only (no characteristic limiting).

References
----------
- van Leer, B. (1979). Towards the ultimate conservative difference scheme. V. A second-order sequel
  to Godunov's method. doi:10.1016/0021-9991(79)90145-1
"""

import equinox as eqx
from jaxtyping import Array, Float

from cfdlab.fv.reconstruction.constant import AbstractReconstruction, cells, check_padded
from cfdlab.fv.reconstruction.limiters import AbstractLimiter

__all__ = ["MUSCL"]


class MUSCL(AbstractReconstruction):
    """Final. MUSCL reconstruction (van Leer 1979).

    Parameters
    ----------
    limiter : AbstractLimiter
        Injected slope limiter.

    Notes
    -----
    ``w_minus_{i+1/2} = w_i + slope_i/2``, ``w_plus_{i-1/2} = w_i - slope_i/2``.

    References
    ----------
    - van Leer (1979). doi:10.1016/0021-9991(79)90145-1

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.fv.reconstruction.limiters import Minmod
    >>> wm, wp = MUSCL(Minmod())(jnp.array([[0.0], [1.0], [3.0], [4.0], [4.0]]))
    >>> wm[:, 0].tolist(), wp[:, 0].tolist()
    ([1.5, 3.5], [2.5, 4.0])
    """

    limiter: AbstractLimiter
    order: int = eqx.field(static=True, init=False, default=2)
    halo: int = eqx.field(static=True, init=False, default=2)

    def __call__(self, w: Float[Array, "m ncomp"]) -> tuple[Float[Array, "nf ncomp"], Float[Array, "nf ncomp"]]:
        """Return ``(w_minus, w_plus)`` of the limited linear reconstruction."""
        check_padded(w, self.halo)
        wl, w0, wr = cells(w, self.halo, -1), cells(w, self.halo, 0), cells(w, self.halo, 1)
        half = 0.5 * self.limiter.slope(w0 - wl, wr - w0)
        return (w0 + half)[:-1], (w0 - half)[1:]
