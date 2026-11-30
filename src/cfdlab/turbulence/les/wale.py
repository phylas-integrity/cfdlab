"""Wall-adapting local eddy-viscosity (WALE) closure of Nicoud and Ducros (1999).

Discretization
    Pointwise algebra on the velocity gradient ``g_ij = du_i / dx_j`` of shape ``(3, 3, *pts)``
    (from ``cfdlab.turbulence.les.base.velocity_gradient`` on the spectral LES grid). No spatial
    operator is applied here.
Design order
    None: the closure is exact pointwise arithmetic (about 60 flops per point).
AD modes
    ``jvp``, reverse mode and ``vmap`` through pure ``jnp`` operations, in ``g`` and in the
    coefficient ``C_w``. The derivative is claimed where ``g != 0``; at ``Sd = 0`` with ``S != 0``
    the powers ``3/2`` and ``5/4`` are differentiable with zero derivative. At ``g = 0`` the value is
    0 by ``jnp.where`` and no derivative is claimed.
Invariants
    ``nu_t >= 0``; ``nu_t = 0`` bitwise in pure shear ``g = a e_1 e_2^T`` (``g g = 0``); ``nu_t`` is
    frame invariant (function of the invariants ``S:S`` and ``Sd:Sd``), quadratic in ``C_w Delta``
    and homogeneous of degree 1 in ``g``; ``nu_t > 0`` in solid rotation, unlike Smagorinsky.
Limitations
    Local algebraic model: no backscatter, no near-wall damping beyond the ``y^3`` behavior built into
    the operator. ``C_w`` is a calibrated constant, not computed dynamically.
Default coefficient
    ``C_w = 0.5``, confirmed from the open author version of Nicoud and Ducros (1999), HAL
    hal-00910373, section 3.1 "Isotropic Turbulence", manuscript p. 15: "The best results were
    obtained with C_w ~ 0.5." and "In the following, the constant C_w is set to 0.5." The a priori
    estimate of section 2.2 (unnumbered equation after eq. 13 and table 1, manuscript p. 13) is a
    range, not this value: "a value of C_w in the range 0.55 <= C_w <= 0.60 is appropriate for
    C_s = 0.18." Section 3.1 also reports a best value "close to 0.45 for a grid with 48^3 points".
    Quotes are verbatim except that sub- and superscripts are written with ``_`` and ``^`` and the
    PDF glyphs U+2248 and U+2264 are written ``~`` and ``<=``.

References
----------
- F. Nicoud, F. Ducros, Flow Turbul. Combust. 62, 183-200, 1999, doi:10.1023/A:1009995426001.
- S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.turbulence.les.base import AbstractEddyViscosity, strain_rate

__all__ = ["WALE", "WALECoefficients"]


class WALECoefficients(eqx.Module):
    """Coefficient set of the WALE closure.

    Parameters
    ----------
    C_w : Array of shape ``()``
        Model constant ``C_w`` (Nicoud and Ducros 1999).

    References
    ----------
    - F. Nicoud, F. Ducros, Flow Turbul. Combust. 62, 183-200, 1999, doi:10.1023/A:1009995426001.
    """

    C_w: Float[Array, ""]


class WALE(AbstractEddyViscosity):
    """WALE eddy viscosity ``nu_t = (C_w Delta)^2 (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4))``.

    Notes
    -----
    With ``g2 = g g`` (``g2_ij = g_ik g_kj``), the traceless symmetric part of the squared gradient
    is ``Sd_ij = (g2_ij + g2_ji) / 2 - delta_ij g2_kk / 3`` and ``S = (g + g^T) / 2`` (Nicoud and
    Ducros 1999, eqs. 10 and 13). ``Sd`` responds to both strain and rotation, so ``nu_t > 0`` in solid
    rotation (``Sd:Sd = 2 |w|^4 / 3`` for ``g = W``, rotation vector ``w``) and ``nu_t = 0`` in pure
    shear, where ``g g = 0``. Near a wall ``nu_t = O(y^3)``. Where ``g = 0`` both terms of the ratio
    vanish and ``nu_t = 0`` by ``jnp.where``.

    References
    ----------
    - F. Nicoud, F. Ducros, Flow Turbul. Combust. 62, 183-200, 1999, doi:10.1023/A:1009995426001.
    """

    def default_coefficients(self) -> WALECoefficients:
        """Return the default coefficient set ``C_w = 0.5``.

        Returns
        -------
        WALECoefficients
            ``C_w = 0.5``, the value used by Nicoud and Ducros (1999) in their simulations
            (section 3.1; locator and quote in the module docstring).

        References
        ----------
        - F. Nicoud, F. Ducros, Flow Turbul. Combust. 62, 183-200, 1999, doi:10.1023/A:1009995426001.
        """
        return WALECoefficients(C_w=jnp.asarray(0.5))

    def __call__(self, g: Float[Array, "3 3 *pts"], delta: float | int, c: eqx.Module) -> Float[Array, "*pts"]:
        """Return the WALE eddy viscosity at every point.

        Parameters
        ----------
        g : Array of shape ``(3, 3, *pts)``
            Velocity gradient ``g_ij = du_i / dx_j``.
        delta : float
            Filter width ``Delta`` (static, ``> 0``).
        c : WALECoefficients
            Coefficient set holding ``C_w``.

        Returns
        -------
        Array of shape ``pts``
            ``nu_t >= 0`` in the dtype of ``g``.

        Raises
        ------
        ValueError
            If ``delta <= 0`` (the ``(3, 3)`` leading shape of ``g`` is the jaxtyping contract).

        Notes
        -----
        ``nu_t = (C_w Delta)^2 (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4))``; the powers use
        ``jnp.power`` (not ``sqrt``) so the derivative at ``Sd = 0`` is 0, not ``0 * inf``.

        References
        ----------
        - F. Nicoud, F. Ducros, Flow Turbul. Combust. 62, 183-200, 1999, doi:10.1023/A:1009995426001.
        """
        delta = float(delta)
        if not delta > 0.0:
            raise ValueError(f"delta must be > 0, got delta={delta}")
        s = strain_rate(g)
        g2 = jnp.einsum("ik...,kj...->ij...", g, g)
        sd = strain_rate(g2) - jnp.eye(3, dtype=g.dtype).reshape(3, 3, *([1] * (g.ndim - 2))) * (jnp.trace(g2) / 3)
        ss = jnp.sum(s * s, axis=(0, 1))
        qd = jnp.sum(sd * sd, axis=(0, 1))
        den = jnp.power(ss, 2.5) + jnp.power(qd, 1.25)
        nonzero = den > 0
        ratio = jnp.power(qd, 1.5) / jnp.where(nonzero, den, jnp.ones_like(den))
        cw = c.C_w.astype(g.dtype)  # pyright: ignore[reportAttributeAccessIssue]  # why: c is the WALECoefficients set
        cd = cw * delta
        return jnp.where(nonzero, cd * cd * ratio, jnp.zeros_like(ratio))
