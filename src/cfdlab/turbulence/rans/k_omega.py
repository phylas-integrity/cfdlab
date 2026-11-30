"""Wilcox (2006) k-omega closure (pointwise terms), as printed on the NASA TMR Wilcox2006 page.

Discretization: none of its own. ``KOmega2006`` implements the pointwise terms of ``AbstractRANSClosure``
(docs/design/phase-10.md section 3.2) for the turbulence variables ``q = (k, omega)``; the geometry models
(homogeneous decay, 1D channel) own the spatial discretization and the time stepping.

Design order: not applicable (pointwise algebra, exact up to round-off).

AD modes: forward and reverse in ``q``, ``grad_u_sq`` and the coefficient PyTree ``c``. Two model-defining
switches have a derivative jump on a set of measure zero and no claimed derivative there: the stress limiter
``omega_hat = max(omega, C_lim sqrt(grad_u_sq / beta_star))`` (tie ``omega^2 = C_lim^2 grad_u_sq / beta_star``)
and the cross-diffusion switch ``sigma_d = 0`` or ``1/8`` (tie ``dk/dy domega/dy = 0``); both are continuous in
value across the tie. The limiter's square root is evaluated only on its active branch (double ``jnp.where``), so
derivatives at ``grad_u_sq = 0`` are finite. In homogeneous decay (``grad_u_sq = 0``, ``omega > 0``) neither
switch is near a tie.

Invariants: ``k = 0`` gives ``nu_t = 0`` and a zero ``k`` source exactly (the wall value ``k_wall = 0``);
``sources`` at ``grad_u_sq = 0`` equals ``homogeneous_rates``.

Limitations: ``f_beta = 1``. The Pope correction ``chi_omega = |Omega_ij Omega_jk S_hat_ki / (beta* omega)^3|``
vanishes identically in 2D (TMR page), hence in the 1D channel and in homogeneous decay without rotation, so it is
not implemented (``beta = beta_0``). The production is the incompressible ``P = nu_t S^2`` with
``S^2 = 2 S_bar_ij S_bar_ij = (dU/dy)^2`` for the channel shear. No k-production limiter (Wilcox2006-klim). The
cross term uses the single wall-normal derivative ``dq`` (1D). No wall-distance dependence (``d`` is unused).

References
----------
- Wilcox, D. C. (2008). Formulation of the k-w turbulence model revisited. AIAA J. 46(11), 2823-2838.
  doi:10.2514/1.36541
- NASA Turbulence Modeling Resource, "The Wilcox k-omega Turbulence Model" (Wilcox2006 section), archived at
  web.archive.org/web/20241222073538/https://turbmodels.larc.nasa.gov/wilcox.html
"""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.turbulence.rans.base import AbstractRANSClosure

__all__ = ["KOmega2006", "KOmega2006Coefficients"]


class KOmega2006Coefficients(eqx.Module):
    """Closure constants of the Wilcox (2006) k-omega model, one scalar array per constant.

    Parameters
    ----------
    sigma_k, sigma_w : Array
        Diffusion coefficients of ``k`` and ``omega`` (TMR: ``sigma_k = 0.6``, ``sigma_omega = 0.5``).
    beta_star : Array
        ``k`` destruction coefficient (``beta^* = 0.09``).
    gamma : Array
        ``omega`` production coefficient (``gamma = 13/25``; ``alpha`` in Wilcox's book).
    beta_0 : Array
        ``omega`` destruction coefficient (``beta_0 = 0.0708``; ``beta = beta_0 f_beta``).
    C_lim : Array
        Stress-limiter coefficient (``C_lim = 7/8``).
    sigma_d : Array
        Cross-diffusion coefficient where ``dk/dx_j domega/dx_j > 0`` (``sigma_do = 1/8``; 0 otherwise).

    Notes
    -----
    ``gamma`` satisfies ``gamma = beta_0 / beta^* - sigma_omega kappa^2 / sqrt(beta^*)`` with ``kappa = 0.40``
    (TMR page): ``0.0708 / 0.09 - 0.5 * 0.16 / 0.3 = 0.52``.
    """

    sigma_k: Float[Array, ""]
    sigma_w: Float[Array, ""]
    beta_star: Float[Array, ""]
    gamma: Float[Array, ""]
    beta_0: Float[Array, ""]
    C_lim: Float[Array, ""]
    sigma_d: Float[Array, ""]


def _cast(c: eqx.Module, like: Array) -> KOmega2006Coefficients:
    """Return the coefficients cast to the dtype of ``like`` (keeps float32 states float32)."""
    if not isinstance(c, KOmega2006Coefficients):
        raise TypeError(f"KOmega2006 expects KOmega2006Coefficients, got {type(c).__name__}")
    return jax.tree.map(lambda a: jnp.asarray(a).astype(like.dtype), c)


def _omega_hat(
    omega: Float[Array, "*pts"], grad_u_sq: Float[Array, "*pts"], c: KOmega2006Coefficients
) -> Float[Array, "*pts"]:
    """Return ``max(omega, C_lim sqrt(grad_u_sq / beta_star))``, the square root on its active branch only."""
    lim_sq = c.C_lim**2 * grad_u_sq / c.beta_star
    keep = omega * omega >= lim_sq
    safe = jnp.where(keep, jnp.ones_like(lim_sq), lim_sq)
    return jnp.where(keep, omega, jnp.sqrt(safe))


class KOmega2006(AbstractRANSClosure):
    """Wilcox (2006) k-omega closure, variables ``(k, omega)`` (final; no static configuration).

    Notes
    -----
    Incompressible form of the TMR Wilcox2006 equations, with ``S^2 = 2 S_bar_ij S_bar_ij`` (``(dU/dy)^2`` in the
    channel) and ``P = nu_t S^2``::

        nu_t      = k / omega_hat,   omega_hat = max(omega, C_lim sqrt(S^2 / beta*))
        dk/dt     = P - beta* k omega + div((nu + sigma_k k / omega) grad k)
        domega/dt = (gamma omega / k) P - beta omega^2 + div((nu + sigma_w k / omega) grad omega)
                    + (sigma_d / omega) grad k . grad omega

    with ``beta = beta_0 f_beta``, ``f_beta = 1`` (``chi_omega = 0`` in 2D) and ``sigma_d = 1/8`` where
    ``grad k . grad omega > 0``, else 0. The ``omega`` production is evaluated as ``gamma (omega / omega_hat) S^2``
    (the ``k`` cancels analytically, so ``k = 0`` at a wall is not a division). The diffusivities use
    ``k / omega``, not ``nu_t``, as printed. ``omega > 0`` is assumed everywhere (``omega`` enters denominators).

    References
    ----------
    - Wilcox, D. C. (2008). Formulation of the k-w turbulence model revisited. doi:10.2514/1.36541
    """

    names: ClassVar[tuple[str, ...]] = ("k", "omega")

    def default_coefficients(self) -> KOmega2006Coefficients:
        """Return the TMR Wilcox2006 constants.

        Returns
        -------
        KOmega2006Coefficients
            ``sigma_k = 0.6``, ``sigma_w = 0.5``, ``beta_star = 0.09``, ``gamma = 13/25``, ``beta_0 = 0.0708``,
            ``C_lim = 7/8``, ``sigma_d = 1/8``, in the default float dtype.
        """
        return KOmega2006Coefficients(
            sigma_k=jnp.asarray(0.6),
            sigma_w=jnp.asarray(0.5),
            beta_star=jnp.asarray(0.09),
            gamma=jnp.asarray(13.0 / 25.0),
            beta_0=jnp.asarray(0.0708),
            C_lim=jnp.asarray(7.0 / 8.0),
            sigma_d=jnp.asarray(1.0 / 8.0),
        )

    def eddy_viscosity(
        self,
        q: Float[Array, " nvar *pts"],
        grad_u_sq: Float[Array, "*pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, "*pts"]:
        """Return ``nu_t = k / omega_hat`` with the stress limiter ``omega_hat``.

        Parameters
        ----------
        q : Array
            ``(k, omega)`` per point.
        grad_u_sq : Array
            ``S^2 = (dU/dy)^2``.
        d : Array
            Wall distance (unused).
        nu : Array
            Kinematic viscosity (unused).
        c : KOmega2006Coefficients
            Coefficient set.

        Returns
        -------
        Array
            ``nu_t`` per point; exactly 0 where ``k = 0``.

        Raises
        ------
        TypeError
            If ``c`` is not a ``KOmega2006Coefficients``.
        """
        cc = _cast(c, q)
        return q[0] / _omega_hat(q[1], grad_u_sq, cc)

    def sources(
        self,
        q: Float[Array, " nvar *pts"],
        grad_u_sq: Float[Array, "*pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return ``(P - beta* k omega, gamma (omega / omega_hat) S^2 - beta_0 omega^2)``.

        Parameters
        ----------
        q : Array
            ``(k, omega)`` per point.
        grad_u_sq : Array
            ``S^2 = (dU/dy)^2``.
        d : Array
            Wall distance (unused).
        nu : Array
            Kinematic viscosity (unused).
        c : KOmega2006Coefficients
            Coefficient set.

        Returns
        -------
        Array
            Production minus destruction of ``k`` and ``omega``.

        Raises
        ------
        TypeError
            If ``c`` is not a ``KOmega2006Coefficients``.
        """
        cc = _cast(c, q)
        k, omega = q[0], q[1]
        omega_hat = _omega_hat(omega, grad_u_sq, cc)
        src_k = k * grad_u_sq / omega_hat - cc.beta_star * k * omega
        src_w = cc.gamma * (omega / omega_hat) * grad_u_sq - cc.beta_0 * omega**2
        return jnp.stack([src_k, src_w])

    def diffusivities(
        self,
        q: Float[Array, " nvar *pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return ``(nu + sigma_k k / omega, nu + sigma_w k / omega)`` (unlimited ``omega``, as printed).

        Parameters
        ----------
        q : Array
            ``(k, omega)`` per point.
        d : Array
            Wall distance (unused).
        nu : Array
            Kinematic viscosity (0-d).
        c : KOmega2006Coefficients
            Coefficient set.

        Returns
        -------
        Array
            Diffusivity of ``k`` and ``omega`` per point.

        Raises
        ------
        TypeError
            If ``c`` is not a ``KOmega2006Coefficients``.
        """
        cc = _cast(c, q)
        ratio = q[0] / q[1]
        nu_q = jnp.asarray(nu).astype(q.dtype)
        return jnp.stack([nu_q + cc.sigma_k * ratio, nu_q + cc.sigma_w * ratio])

    def cross_terms(
        self,
        q: Float[Array, " nvar *pts"],
        dq: Float[Array, " nvar *pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return ``(0, (sigma_d / omega) dk/dy domega/dy)`` with ``sigma_d = 0`` where the product is ``<= 0``.

        Parameters
        ----------
        q : Array
            ``(k, omega)`` per point.
        dq : Array
            Wall-normal derivatives ``(dk/dy, domega/dy)``.
        d : Array
            Wall distance (unused).
        nu : Array
            Kinematic viscosity (unused).
        c : KOmega2006Coefficients
            Coefficient set.

        Returns
        -------
        Array
            Cross-diffusion term per variable and point (the ``k`` row is zero).

        Raises
        ------
        TypeError
            If ``c`` is not a ``KOmega2006Coefficients``.
        """
        cc = _cast(c, q)
        prod = dq[0] * dq[1]
        cd = jnp.where(prod > 0, cc.sigma_d * prod / q[1], jnp.zeros_like(prod))
        return jnp.stack([jnp.zeros_like(cd), cd])

    def homogeneous_rates(self, q: Float[Array, " nvar"], c: eqx.Module) -> Float[Array, " nvar"]:
        """Return ``(-beta* k omega, -beta_0 omega^2)``, homogeneous decay with ``f_beta = 1``.

        Parameters
        ----------
        q : Array
            ``(k, omega)`` at one point.
        c : KOmega2006Coefficients
            Coefficient set.

        Returns
        -------
        Array
            ``(dk/dt, domega/dt)``; the power-law solution decays as ``k ~ t^(-beta* / beta_0)``.

        Raises
        ------
        TypeError
            If ``c`` is not a ``KOmega2006Coefficients``.
        """
        cc = _cast(c, q)
        k, omega = q[0], q[1]
        return jnp.stack([-cc.beta_star * k * omega, -cc.beta_0 * omega**2])
