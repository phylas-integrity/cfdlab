"""Smagorinsky eddy viscosity ``nu_t = (C_s Delta)^2 |S|`` of the spectral LES models.

Discretization
    Pointwise algebra on the physical velocity gradient ``g_ij = du_i / dx_j`` (from
    ``cfdlab.turbulence.les.base.velocity_gradient``): ``S = (g + g^T) / 2``,
    ``|S| = sqrt(2 S_ij S_ij)``, ``nu_t = (C_s Delta)^2 |S|``. No spatial discretization of its own.
Design order
    None (exact pointwise formula, one rounding per operation, about 24 operations per point).
AD modes
    Pure ``jnp``: ``jvp``, reverse mode and ``vmap``. Differentiable in ``g`` wherever ``S != 0``
    and everywhere in ``C_s``. At ``S = 0`` the magnitude ``|S|`` has a cone singularity; a
    double ``jnp.where`` returns ``nu_t = 0`` with a finite (zero) derivative there, and no
    derivative is claimed at that point.
Invariants
    ``nu_t >= 0``; ``nu_t = 0`` bitwise in solid rotation (antisymmetric ``g``, ``S = 0`` bitwise);
    frame invariant (``|S|`` is an invariant of ``S``); homogeneous of degree 2 in ``C_s`` and
    ``Delta`` and of degree 1 in ``g``.
Limitations
    Nonzero in pure shear and at walls (the known Smagorinsky defect that WALE removes); the
    constant ``C_s`` is not adapted to the flow (see the dynamic procedure).
Default coefficient
    ``C_s = 0.17`` is a conventional value with no numerical claim. Its citation to Pope (2000)
    eq. 13.128 could not be checked: no open copy of the book was readable (phase 10 amendment 6).
    The LES rows therefore take ``C_s`` from the case parameters (amendment 5), not from
    ``default_coefficients``.

References
----------
- J. Smagorinsky, General circulation experiments with the primitive equations, Mon. Weather Rev.
  91, 99-164, 1963, doi:10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2.
- S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.turbulence.les.base import AbstractEddyViscosity, strain_rate

__all__ = ["Smagorinsky", "SmagorinskyCoefficients"]


class SmagorinskyCoefficients(eqx.Module):
    """Coefficient set of the Smagorinsky model.

    Parameters
    ----------
    c_s : scalar float array
        Smagorinsky constant ``C_s``.

    References
    ----------
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """

    c_s: Float[Array, ""]


class Smagorinsky(AbstractEddyViscosity):
    """Smagorinsky (1963) eddy viscosity ``nu_t = (C_s Delta)^2 |S|``, ``|S| = sqrt(2 S:S)``.

    Notes
    -----
    With ``S_ij = (g_ij + g_ji) / 2`` the characteristic filtered rate of strain is
    ``|S| = (2 S_ij S_ij)^(1/2)`` and the model is ``nu_t = l_S^2 |S|`` with the Smagorinsky
    length ``l_S = C_s Delta`` (Smagorinsky 1963; Pope 2000, section 13.4). The residual stress is
    ``tau_ij^r = -2 nu_t S_ij``. The default ``C_s = 0.17`` is conventional, with no numerical
    claim (see the module docstring).

    References
    ----------
    - J. Smagorinsky, Mon. Weather Rev. 91, 99-164, 1963,
      doi:10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2.
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """

    def default_coefficients(self) -> SmagorinskyCoefficients:
        """Return the conventional coefficient set ``C_s = 0.17`` (no numerical claim).

        Returns
        -------
        SmagorinskyCoefficients
            One scalar float array field ``c_s``. The value is not verified against a primary
            source (phase 10 amendment 6); the LES rows take ``C_s`` from the case parameters.
        """
        return SmagorinskyCoefficients(c_s=jnp.asarray(0.17))

    def __call__(self, g: Float[Array, "3 3 *pts"], delta: float | int, c: eqx.Module) -> Float[Array, "*pts"]:
        """Return ``nu_t = (C_s Delta)^2 sqrt(2 S:S)`` at every point.

        Parameters
        ----------
        g : Array of shape ``(3, 3, *pts)``
            Velocity gradient ``g_ij = du_i / dx_j``.
        delta : float
            Filter width ``Delta`` (static, ``> 0``; an int is coerced with ``float()``).
        c : SmagorinskyCoefficients
            Coefficient set; ``c_s`` is cast to the dtype of ``g``.

        Returns
        -------
        Array of shape ``pts``
            ``nu_t >= 0`` in the dtype of ``g``.

        Raises
        ------
        ValueError
            If ``delta <= 0``.
        TypeError
            If ``c`` is not a ``SmagorinskyCoefficients``.

        Notes
        -----
        ``|S|`` is evaluated as ``where(q > 0, sqrt(where(q > 0, q, 1)), 0)`` with ``q = 2 S:S``,
        so the value at ``S = 0`` is 0 and its derivative is finite (not claimed).
        """
        delta = float(delta)
        if not delta > 0.0:
            raise ValueError(f"delta must be > 0, got delta={delta}")
        if not isinstance(c, SmagorinskyCoefficients):
            raise TypeError(f"c must be a SmagorinskyCoefficients, got {type(c).__name__}")
        s = strain_rate(g)
        q = 2.0 * jnp.sum(s * s, axis=(0, 1))
        pos = q > 0
        mag = jnp.where(pos, jnp.sqrt(jnp.where(pos, q, jnp.ones_like(q))), jnp.zeros_like(q))
        cd = jnp.asarray(c.c_s).astype(g.dtype) * delta
        return cd * cd * mag
