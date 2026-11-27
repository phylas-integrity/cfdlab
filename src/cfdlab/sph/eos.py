"""Tait (Cole) equation of state for weakly compressible SPH.

Discretization: pointwise algebraic law ``p = B ((rho / rho0)^gamma - 1)`` with ``B = rho0 c0^2 / gamma``
(Monaghan 1994) and its inverse ``rho = rho0 (p / B + 1)^(1 / gamma)``; ``c0`` is the reference sound speed
(``dp/drho = c0^2`` at ``rho0``).

Design order: not applicable (exact algebraic law; ``density(pressure(rho)) = rho`` to round-off).

AD modes: ``pressure`` is smooth for ``rho > 0``; ``density`` is smooth for ``p > -B``. Both are pure ``jnp`` and
differentiable in forward and reverse mode. The fractional power in ``density`` is evaluated on an argument
guarded by ``jnp.where``, so the cavitation branch ``p <= -B`` (no real inverse) returns 0 with finite derivatives.

Invariants: ``pressure(rho0) = 0``; ``pressure`` is strictly increasing in ``rho > 0``; ``density`` is its inverse.

Limitations: barotropic only (no energy equation); ``gamma >= 1``; densities ``<= 0`` are outside the law and the
inverse returns 0 below the cavitation pressure ``-B`` instead of raising.

References
----------
- Monaghan, J. J. (1994). Simulating free surface flows with SPH. J. Comput. Phys. 110, 399-406.
  doi:10.1006/jcph.1994.1034
- Monaghan, J. J. (2005). Smoothed particle hydrodynamics. Rep. Prog. Phys. 68, 1703-1759.
  doi:10.1088/0034-4885/68/8/R01
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

__all__ = ["TaitEOS"]


class TaitEOS(eqx.Module):
    r"""Plain, final. Tait equation of state ``p = B ((rho/rho0)^gamma - 1)``, ``B = rho0 c0^2 / gamma``.

    Parameters
    ----------
    rho0 : float
        Reference density, ``> 0``.
    c0 : float
        Reference (numerical) sound speed, ``> 0``.
    gamma : float, default 7
        Polytropic exponent, ``>= 1``.

    Raises
    ------
    ValueError
        If ``rho0 <= 0``, ``c0 <= 0`` or ``gamma < 1``.

    Notes
    -----
    .. math:: p = B \left[\left(\frac{\rho}{\rho_0}\right)^\gamma - 1\right], \qquad B = \frac{\rho_0 c_0^2}{\gamma}

    References
    ----------
    - Monaghan, J. J. (1994). doi:10.1006/jcph.1994.1034

    Examples
    --------
    >>> float(TaitEOS(rho0=1000.0, c0=10.0, gamma=2.0).pressure(jnp.asarray([2000.0]))[0])
    150000.0
    """

    rho0: float | int = eqx.field(static=True, converter=float)
    c0: float | int = eqx.field(static=True, converter=float)
    gamma: float | int = eqx.field(static=True, converter=float, default=7.0)

    def __check_init__(self) -> None:
        """Validate the section 2.2 rules."""
        if not self.rho0 > 0:
            raise ValueError(f"rho0 must be > 0, got {self.rho0}")
        if not self.c0 > 0:
            raise ValueError(f"c0 must be > 0, got {self.c0}")
        if not self.gamma >= 1:
            raise ValueError(f"gamma must be >= 1, got {self.gamma}")

    @property
    def B(self) -> float:
        """Pressure scale ``B = rho0 c0^2 / gamma``."""
        return self.rho0 * self.c0**2 / self.gamma

    def pressure(self, rho: Float[Array, " cap"]) -> Float[Array, " cap"]:
        r"""Pressure of the density.

        Parameters
        ----------
        rho : Array of shape ``(cap,)``
            Densities (positive).

        Returns
        -------
        Array of shape ``(cap,)``
            ``B ((rho/rho0)^gamma - 1)``, same dtype as ``rho``.
        """
        return self.B * ((rho / self.rho0) ** self.gamma - 1.0)

    def density(self, p: Float[Array, " cap"]) -> Float[Array, " cap"]:
        r"""Inverse law: density of the pressure.

        Parameters
        ----------
        p : Array of shape ``(cap,)``
            Pressures.

        Returns
        -------
        Array of shape ``(cap,)``
            ``rho0 (p/B + 1)^(1/gamma)`` for ``p > -B`` and 0 otherwise, same dtype as ``p``.

        Notes
        -----
        .. math:: \rho = \rho_0 \left(\frac{p}{B} + 1\right)^{1/\gamma}

        The power is taken of ``jnp.where(s > 0, s, 1)``, ``s = p/B + 1``, so no NaN reaches a derivative.
        """
        s = p / self.B + 1.0
        pos = s > 0
        safe = jnp.where(pos, s, jnp.ones_like(s))
        return jnp.where(pos, self.rho0 * safe ** (1.0 / self.gamma), jnp.zeros_like(s))
